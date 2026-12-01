# Power BI dashboard: build guide

The pipeline writes everything the dashboard needs to `powerbi/data/`. Build the report in
Power BI Desktop and save it as `powerbi/customer_profiling.pbix`. Then take screenshots of
each page into `powerbi/screenshots/` so the dashboard shows on GitHub without Power BI.

## 1. Load the data

**Home → Get data → Text/CSV** and load these files:

| File | Grain | Role |
|---|---|---|
| `prescribers.csv` | 1 row per prescriber (5,979) | main fact table |
| `territories.csv` | 1 row per territory (24) | dimension, with region and lat/lon |
| `monthly_share.csv` | territory × month × product | therapeutic-share trend |
| `segment_summary.csv`, `territory_summary.csv` | pre-aggregated | optional (the measures below compute the same values) |

In Power Query, check these types: `propensity`, `brand_share` and the other `*_share`
columns are Decimal; `month` is Date; `*_decile` and `*_order` are Whole number.

## 2. Model

**Model view.** Create these relationships (both single direction, one-to-many):

- `territories[territory_id]` 1 → * `prescribers[territory_id]`
- `territories[territory_id]` 1 → * `monthly_share[territory_id]`

Hide `prescribers[territory]`, `prescribers[region]` and `prescribers[country]`, and use the
`territories` columns for the map and slicers, so every visual filters through one table.

**Sort by column** (Column tools → Sort by column):

- `value_band` by `value_band_order`
- `propensity_band` by `propensity_band_order`
- `segment_name` by `segment_order`

**Data category** (Column tools → Data category):

- `territories[region]` → *State or Province*
- `territories[country]` → *Country*
- `territories[latitude]` / `territories[longitude]` → *Latitude* / *Longitude*

## 3. Measures

Create a blank table called `_Measures` and add these:

```DAX
Prescribers = COUNTROWS ( prescribers )

Total Rx = SUM ( prescribers[rx_volume] )

Target Rx = SUMX ( prescribers, prescribers[rx_volume] * prescribers[brand_share] )

Brand Share = DIVIDE ( [Target Rx], [Total Rx] )

Net Sales = SUM ( prescribers[net_sales_gbp] )

Avg Propensity = AVERAGE ( prescribers[propensity] )

Expected Switchers = SUM ( prescribers[propensity] )

Tier 1 Prescribers =
    CALCULATE ( [Prescribers], prescribers[call_priority] = "Tier 1" )

Tier 1 % = DIVIDE ( [Tier 1 Prescribers], [Prescribers] )

Current Calls = SUM ( prescribers[rep_calls_12m] )

Recommended Calls = SUM ( prescribers[recommended_calls_12m] )

Call Change % = DIVIDE ( [Recommended Calls] - [Current Calls], [Current Calls] )

Share of Calls Today =
    DIVIDE ( [Current Calls], CALCULATE ( [Current Calls], ALL ( prescribers[call_priority] ) ) )

Share of Calls Plan =
    DIVIDE ( [Recommended Calls], CALCULATE ( [Recommended Calls], ALL ( prescribers[call_priority] ) ) )

Glucora Share (monthly) =
    DIVIDE (
        CALCULATE ( SUM ( monthly_share[scripts] ), monthly_share[product] = "Glucora" ),
        CALCULATE ( SUM ( monthly_share[scripts] ),
                    REMOVEFILTERS ( monthly_share[product], monthly_share[drug_class] ) )
    )
```

Format `Brand Share`, `Avg Propensity`, `Tier 1 %`, `Call Change %`, the two `Share of Calls`
measures and `Glucora Share (monthly)` as percentages. Format `Net Sales` as £ currency.

## 4. Pages

Put the same **slicers** on every page: `territories[region]`, `prescribers[specialty]` and
`prescribers[segment_name]`. Use **View → Sync slicers** to link them across pages.

### Page 1: Territory overview

- **KPI cards:** Prescribers, Total Rx, Brand Share, Expected Switchers, Tier 1 Prescribers.
- **Filled map:** Location = `territories[region]`, Tooltips = Prescribers, Tier 1 %,
  Brand Share. Colour by `Tier 1 Prescribers` (Format → Fill colours → fx → gradient,
  light to dark blue). This is the prescriber-density / opportunity map.
  - Fallback if a region does not shade (some UK region names geocode poorly), or if your
    version no longer has the Filled map visual: use **Map** or **Azure Maps** with
    Latitude/Longitude from `territories`, bubble size = Prescribers, colour = Tier 1 %.
- **Line chart:** X = `monthly_share[month]`, Y = `Glucora Share (monthly)`. Add a
  constant line or a background shape at October 2025 to mark the start of the outcome
  window.
- **Bar chart:** `territories[territory]` by Expected Switchers, sorted descending.

### Page 2: Prescriber profiling

- **Scatter chart:** X = `prescribers[brand_share]` (brand loyalty) or `propensity`,
  Y = `prescribers[rx_volume]`, Values/Details = `prescriber_id`, Legend = `segment_name`.
  With 5,979 points, open Format → General → Data volume and set it to 6000 (or more) so
  Power BI does not sample the points.
  Add average lines (Analytics pane) for X and Y. The top-right quadrant is high
  volume + high loyalty/propensity.
- **Clustered bar chart:** segment_name by Avg Propensity and Brand Share.
- **Table:** segment_name, Prescribers, Total Rx, Net Sales, Avg Propensity.

### Page 3: Call-frequency guidance

- **Matrix:** Rows = `value_band`, Columns = `propensity_band`, Values = Prescribers.
  Conditional formatting → background colour by value. This is the call-priority grid
  (High × High = Tier 1).
- **Clustered column chart:** Axis = `call_priority`, Values = Share of Calls Today and
  Share of Calls Plan. It shows the re-allocation with the same total number of calls.
- **Table by territory:** territory, Prescribers, Tier 1 Prescribers, Current Calls,
  Recommended Calls, Call Change %. Add data bars on Call Change %.
- **Call list (table):** prescriber_id, territory, specialty, segment_name, propensity,
  value_decile, call_priority, recommended_channel, rep_calls_12m, recommended_calls_12m.
  Filter it to call_priority = Tier 1 and sort by propensity, descending. This is the list
  a rep actually works from.

## 5. Refresh

After re-running `python run_pipeline.py`, click **Home → Refresh**. The CSV paths are
absolute in Power Query. If you move the folder, update them in **Transform data → Data
source settings**.
