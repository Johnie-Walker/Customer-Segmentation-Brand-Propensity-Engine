"""
Generate the Power BI dashboard as a Power BI Project (PBIP), the text-based format that
Power BI Desktop opens directly (File -> Open -> CustomerProfiling.pbip).

    powerbi/CustomerProfiling.pbip
    powerbi/CustomerProfiling.SemanticModel/   tables, Power Query, relationships, DAX (TMDL)
    powerbi/CustomerProfiling.Report/          3 report pages and their visuals (PBIR JSON)

The semantic model loads the CSVs written by powerbi_export.py from the DataFolder
parameter, which is set to this repo's powerbi/data folder. Re-run this script after
moving the repo, or edit the parameter in Power BI (Transform data -> Edit parameters).

Lineage tags are uuid5 hashes of object names, so re-running gives identical files and
clean git diffs.
"""
import json
import shutil
import sys
import uuid
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import POWERBI, ROOT  # noqa: E402
import plot_style as ps  # noqa: E402

NAME = "CustomerProfiling"
PBI_DIR = ROOT / "powerbi"
SM_DIR = PBI_DIR / f"{NAME}.SemanticModel"
RPT_DIR = PBI_DIR / f"{NAME}.Report"
BASE_THEME_SRC = Path(__file__).resolve().parent / "powerbi_assets" / "CY24SU10.json"

SCHEMA = "https://developer.microsoft.com/json-schemas/fabric"
THEME_VERSION = {"visual": "1.8.95", "report": "2.0.95", "page": "1.3.95"}
MEASURES_TABLE = "Key Measures"
# The Azure Maps visual only renders for a signed-in Power BI user. The default is a
# longitude (X) / latitude (Y) bubble chart that renders offline for anyone; set True to
# use the Azure map instead.
USE_AZURE_MAP = False
NS = uuid.UUID("6f1c2b8e-4a0d-4c55-9d3e-2b7f6a1e9c11")


def tag(*parts):
    return str(uuid.uuid5(NS, "/".join(parts)))


def q(name):
    """Quote a TMDL object name."""
    return "'" + name.replace("'", "''") + "'"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path, obj):
    write(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


# =========================================================================== model
# column: (name, tmdl dataType, M type, summarizeBy, extra properties)
INT, DBL, STR, BOOL, DATE = ("int64", "Int64.Type"), ("double", "type number"), \
    ("string", "type text"), ("boolean", "type logical"), ("dateTime", "type date")

TABLES = {
    "prescribers": dict(
        csv="prescribers.csv",
        drop=["territory", "region", "country"],   # use the territories dimension instead
        blanks_to_null=["switched_actual"],
        columns=[
            ("prescriber_id", STR, "none", {"isKey": True}),
            ("specialty", STR, "none", {}),
            ("practice_setting", STR, "none", {}),
            ("years_in_practice", INT, "none", {}),
            ("territory_id", STR, "none", {"isHidden": True}),
            ("segment_name", STR, "none", {"sortByColumn": "segment_order"}),
            ("segment_order", INT, "none", {"isHidden": True}),
            ("rx_volume", INT, "sum", {"formatString": "#,0"}),
            ("unique_patients", INT, "sum", {"formatString": "#,0"}),
            ("brand_share", DBL, "none", {"formatString": "0.0%"}),
            ("generic_share", DBL, "none", {"formatString": "0.0%"}),
            ("premium_class_share", DBL, "none", {"formatString": "0.0%"}),
            ("new_rx_share", DBL, "none", {"formatString": "0.0%"}),
            ("net_sales_gbp", DBL, "sum", {"formatString": "£#,0"}),
            ("switched_actual", DBL, "none", {"formatString": "0"}),
            ("model_eligible", BOOL, "none", {}),
            ("propensity", DBL, "none", {"formatString": "0.0%"}),
            ("propensity_decile", INT, "none", {}),
            ("propensity_band", STR, "none", {"sortByColumn": "propensity_band_order"}),
            ("propensity_band_order", INT, "none", {"isHidden": True}),
            ("value_decile", INT, "none", {}),
            ("value_band", STR, "none", {"sortByColumn": "value_band_order"}),
            ("value_band_order", INT, "none", {"isHidden": True}),
            ("call_priority", STR, "none", {}),
            ("recommended_channel", STR, "none", {}),
            ("rep_calls_12m", INT, "sum", {"formatString": "#,0"}),
            ("recommended_calls_12m", INT, "sum", {"formatString": "#,0"}),
            ("call_gap", INT, "sum", {"formatString": "+#,0;-#,0;0"}),
        ],
    ),
    "territories": dict(
        csv="territories.csv",
        drop=[],
        blanks_to_null=[],
        columns=[
            ("territory_id", STR, "none", {"isKey": True}),
            ("territory", STR, "none", {}),
            ("region", STR, "none", {"dataCategory": "StateOrProvince"}),
            ("country", STR, "none", {"dataCategory": "Country"}),
            ("latitude", DBL, "none", {"dataCategory": "Latitude"}),
            ("longitude", DBL, "none", {"dataCategory": "Longitude"}),
        ],
    ),
    "monthly_share": dict(
        csv="monthly_share.csv",
        drop=[],
        blanks_to_null=[],
        columns=[
            ("territory_id", STR, "none", {"isHidden": True}),
            ("month", DATE, "none", {"formatString": "mmm yyyy"}),
            ("product", STR, "none", {}),
            ("drug_class", STR, "none", {}),
            ("scripts", INT, "sum", {"formatString": "#,0"}),
            ("window", STR, "none", {}),
        ],
    ),
}

RELATIONSHIPS = [
    ("prescribers", "territory_id", "territories", "territory_id"),
    ("monthly_share", "territory_id", "territories", "territory_id"),
]

# name: (DAX, format string, display folder)
MEASURES = {
    "Prescribers": ("COUNTROWS ( prescribers )", "#,0", "Volume"),
    "Total Rx": ("SUM ( prescribers[rx_volume] )", "#,0", "Volume"),
    "Target Rx": ("SUMX ( prescribers, prescribers[rx_volume] * prescribers[brand_share] )", "#,0", "Volume"),
    "Brand Share": ("DIVIDE ( [Target Rx], [Total Rx] )", "0.0%", "Brand"),
    "Net Sales": ("SUM ( prescribers[net_sales_gbp] )", "£#,0", "Volume"),
    "Avg Rx Volume": ("AVERAGE ( prescribers[rx_volume] )", "#,0", "Profiling"),
    "Avg Brand Share": ("AVERAGE ( prescribers[brand_share] )", "0.0%", "Profiling"),
    "Avg Propensity": ("AVERAGE ( prescribers[propensity] )", "0.0%", "Propensity"),
    "Expected Switchers": ("SUM ( prescribers[propensity] )", "#,0", "Propensity"),
    "Actual Switch Rate": ("AVERAGE ( prescribers[switched_actual] )", "0.0%", "Propensity"),
    "Tier 1 Prescribers": ('CALCULATE ( [Prescribers], prescribers[call_priority] = "Tier 1" )', "#,0", "Call plan"),
    "Tier 1 %": ("DIVIDE ( [Tier 1 Prescribers], [Prescribers] )", "0.0%", "Call plan"),
    "Current Calls": ("SUM ( prescribers[rep_calls_12m] )", "#,0", "Call plan"),
    "Recommended Calls": ("SUM ( prescribers[recommended_calls_12m] )", "#,0", "Call plan"),
    "Call Change %": ("DIVIDE ( [Recommended Calls] - [Current Calls], [Current Calls] )", "+0%;-0%;0%", "Call plan"),
    "Share of Net Sales": ("DIVIDE ( [Net Sales], CALCULATE ( [Net Sales], ALL ( prescribers[call_priority] ) ) )", "0%", "Call plan"),
    "Share of Calls Today": ("DIVIDE ( [Current Calls], CALCULATE ( [Current Calls], ALL ( prescribers[call_priority] ) ) )", "0%", "Call plan"),
    "Share of Calls Plan": ("DIVIDE ( [Recommended Calls], CALCULATE ( [Recommended Calls], ALL ( prescribers[call_priority] ) ) )", "0%", "Call plan"),
    "Latitude": ("AVERAGE ( territories[latitude] )", "0.00", "Map"),
    "Longitude": ("AVERAGE ( territories[longitude] )", "0.00", "Map"),
    "Glucora Share (monthly)": (
        'DIVIDE ( CALCULATE ( SUM ( monthly_share[scripts] ), monthly_share[product] = "Glucora" ), '
        "CALCULATE ( SUM ( monthly_share[scripts] ), REMOVEFILTERS ( monthly_share[product], monthly_share[drug_class] ) ) )",
        "0.0%", "Brand"),
}


def m_query(tname, spec):
    types = ", ".join(f'{{"{c}", {t[1]}}}' for c, t, _, _ in spec["columns"])
    lines = [
        "let",
        f'    Source = Csv.Document(File.Contents(DataFolder & "{spec["csv"]}"), '
        '[Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),',
        "    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),",
    ]
    step = "Promoted"
    if spec["drop"]:
        cols = ", ".join(f'"{c}"' for c in spec["drop"])
        lines.append(f"    Dropped = Table.RemoveColumns({step}, {{{cols}}}),")
        step = "Dropped"
    if spec["blanks_to_null"]:
        cols = ", ".join(f'"{c}"' for c in spec["blanks_to_null"])
        lines.append(f'    Blanks = Table.ReplaceValue({step}, "", null, Replacer.ReplaceValue, {{{cols}}}),')
        step = "Blanks"
    lines.append(f'    Typed = Table.TransformColumnTypes({step}, {{{types}}}, "en-US")')
    lines += ["in", "    Typed"]
    return lines


def table_tmdl(tname, spec):
    out = [f"table {q(tname)}", f"\tlineageTag: {tag('table', tname)}", ""]
    for c, (dtype, _), summ, extra in spec["columns"]:
        out.append(f"\tcolumn {q(c)}")
        out.append(f"\t\tdataType: {dtype}")
        if extra.get("isKey"):
            out.append("\t\tisKey")
        if extra.get("isHidden"):
            out.append("\t\tisHidden")
        if "formatString" in extra:
            out.append(f"\t\tformatString: {extra['formatString']}")
        if "dataCategory" in extra:
            out.append(f"\t\tdataCategory: {extra['dataCategory']}")
        out.append(f"\t\tlineageTag: {tag('column', tname, c)}")
        out.append(f"\t\tsummarizeBy: {summ}")
        out.append(f"\t\tsourceColumn: {c}")
        if "sortByColumn" in extra:
            out.append(f"\t\tsortByColumn: {q(extra['sortByColumn'])}")
        out += ["", "\t\tannotation SummarizationSetBy = User", ""]
    out.append(f"\tpartition {q(tname)} = m")
    out.append("\t\tmode: import")
    out.append("\t\tsource =")
    out += ["\t\t\t\t" + line for line in m_query(tname, spec)]
    out += ["", "\tannotation PBI_ResultType = Table", ""]
    return "\n".join(out)


def measures_table_tmdl():
    t = MEASURES_TABLE
    out = [f"table {q(t)}", f"\tlineageTag: {tag('table', t)}", ""]
    for name, (dax, fmt, folder) in MEASURES.items():
        out.append(f"\tmeasure {q(name)} = {dax}")
        out.append(f"\t\tformatString: {fmt}")
        out.append(f"\t\tdisplayFolder: {folder}")
        out.append(f"\t\tlineageTag: {tag('measure', name)}")
        out.append("")
    out += [
        "\tcolumn 'Measure Placeholder'",
        "\t\tdataType: string",
        "\t\tisHidden",
        f"\t\tlineageTag: {tag('column', t, 'placeholder')}",
        "\t\tsummarizeBy: none",
        "\t\tsourceColumn: Measure Placeholder",
        "",
        "\t\tannotation SummarizationSetBy = Automatic",
        "",
        f"\tpartition {q(t)} = m",
        "\t\tmode: import",
        "\t\tsource =",
        "\t\t\t\tlet",
        '\t\t\t\t    Source = #table(type table [#"Measure Placeholder" = text], {})',
        "\t\t\t\tin",
        "\t\t\t\t    Source",
        "",
        "\tannotation PBI_ResultType = Table",
        "",
    ]
    return "\n".join(out)


def build_semantic_model():
    d = SM_DIR / "definition"
    write_json(SM_DIR / "definition.pbism", {
        "$schema": f"{SCHEMA}/item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.2",
        "settings": {},
    })
    write_json(SM_DIR / ".platform", {
        "$schema": f"{SCHEMA}/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "SemanticModel", "displayName": NAME},
        "config": {"version": "2.0", "logicalId": tag("semanticModel", NAME)},
    })
    write(d / "database.tmdl", "database\n\tcompatibilityLevel: 1601\n\n")

    all_tables = list(TABLES) + [MEASURES_TABLE]
    query_order = json.dumps(["DataFolder"] + all_tables)
    model = [
        "model Model",
        "\tculture: en-GB",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "\tsourceQueryCulture: en-GB",
        "\tdataAccessOptions",
        "\t\tlegacyRedirects",
        "\t\treturnErrorValuesAsNull",
        "",
        "annotation __PBI_TimeIntelligenceEnabled = 0",
        "",
        f"annotation PBI_QueryOrder = {query_order}",
        "",
        'annotation PBI_ProTooling = ["DevMode"]',
        "",
    ] + [f"ref table {q(t)}" for t in all_tables] + [""]
    write(d / "model.tmdl", "\n".join(model))

    folder = str(POWERBI.resolve()) + "\\"
    write(d / "expressions.tmdl", "\n".join([
        f'expression DataFolder = "{folder}" meta [IsParameterQuery = true, Type = "Text", IsParameterQueryRequired = true]',
        f"\tlineageTag: {tag('expression', 'DataFolder')}",
        "",
        "\tannotation PBI_ResultType = Text",
        "",
    ]))

    rel = []
    for ft, fc, tt, tc in RELATIONSHIPS:
        rel += [f"relationship {tag('rel', ft, fc, tt, tc)}",
                f"\tfromColumn: {q(ft)}.{q(fc)}",
                f"\ttoColumn: {q(tt)}.{q(tc)}", ""]
    write(d / "relationships.tmdl", "\n".join(rel))

    for tname, spec in TABLES.items():
        write(d / "tables" / f"{tname}.tmdl", table_tmdl(tname, spec))
    write(d / "tables" / f"{MEASURES_TABLE}.tmdl", measures_table_tmdl())


# =========================================================================== report
def lit(value):
    return {"expr": {"Literal": {"Value": value}}}


def s(text):
    """Power BI string literal."""
    return "'" + text.replace("'", "''") + "'"


def col(entity, prop):
    return {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def meas(prop, entity=MEASURES_TABLE):
    return {"Measure": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def proj(field, display=None, active=None):
    kind = "Column" if "Column" in field else "Measure"
    ent = field[kind]["Expression"]["SourceRef"]["Entity"]
    prop = field[kind]["Property"]
    p = {"field": field, "queryRef": f"{ent}.{prop}", "nativeQueryRef": prop}
    if display:
        p["displayName"] = display
    if active is not None:
        p["active"] = active
    return p


def roles(**kw):
    return {role: {"projections": items} for role, items in kw.items()}


def title_objs(text, subtitle=None):
    o = {"title": [{"properties": {"show": lit("true"), "text": lit(s(text)),
                                   "fontSize": lit("12D"), "bold": lit("true")}}]}
    if subtitle:
        o["subTitle"] = [{"properties": {"show": lit("true"), "text": lit(s(subtitle))}}]
    return o


class Page:
    def __init__(self, name, display):
        self.name, self.display, self.visuals = name, display, []

    def add(self, name, vtype, x, y, w, h, query=None, objects=None, vco=None,
            sort=None, filters=None, sync=None):
        z = (len(self.visuals) + 1) * 1000
        v = {"$schema": f"{SCHEMA}/item/report/definition/visualContainer/2.4.0/schema.json",
             "name": name,
             "position": {"x": x, "y": y, "z": z, "height": h, "width": w, "tabOrder": z}}
        if filters:
            v["filterConfig"] = {"filters": filters}
        vis = {"visualType": vtype}
        if query is not None:
            vis["query"] = {"queryState": query}
            if sort:
                vis["query"]["sortDefinition"] = {"sort": sort, "isDefaultSort": False}
        if objects:
            vis["objects"] = objects
        if vco:
            vis["visualContainerObjects"] = vco
        if sync:
            vis["syncGroup"] = {"groupName": sync, "fieldChanges": True, "filterChanges": True}
        vis["drillFilterOtherVisuals"] = True
        v["visual"] = vis
        self.visuals.append(v)
        return v


def textbox(page, name, x, y, w, h, title, subtitle):
    runs = [{"textRuns": [{"value": title, "textStyle": {"fontWeight": "bold", "fontSize": "20pt",
                                                         "color": ps.TEXT}}]},
            {"textRuns": [{"value": subtitle, "textStyle": {"fontSize": "10pt", "color": ps.TEXT_2}}]}]
    page.add(name, "textbox", x, y, w, h, objects={"general": [{"properties": {"paragraphs": runs}}]})


def slicers(page):
    for i, (label, field) in enumerate([("Region", col("territories", "region")),
                                        ("Specialty", col("prescribers", "specialty")),
                                        ("Segment", col("prescribers", "segment_name"))]):
        page.add(f"slicer_{label.lower()}", "slicer", 640 + i * 210, 12, 200, 56,
                 query=roles(Values=[proj(field, display=label, active=True)]),
                 objects={"data": [{"properties": {"mode": lit("'Dropdown'")}}]},
                 sync=label)


def no_axis_titles():
    """Hide axis titles: the visual title already says what is plotted."""
    off = {"properties": {"showAxisTitle": lit("false")}}
    return {"categoryAxis": [off], "valueAxis": [off]}


def sort_by(field, direction="Descending"):
    return [{"field": field, "direction": direction}]


def tier_filter():
    return [{
        "name": "tier1_only",
        "field": col("prescribers", "call_priority"),
        "type": "Categorical",
        "filter": {
            "Version": 2,
            "From": [{"Name": "p", "Entity": "prescribers", "Type": 0}],
            "Where": [{"Condition": {"In": {
                "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "p"}},
                                            "Property": "call_priority"}}],
                "Values": [[{"Literal": {"Value": "'Tier 1'"}}]],
            }}}],
        },
        "howCreated": "User",
    }]


def matrix_gradient(measure_name):
    """Background colour scale on the matrix values (light -> dark blue)."""
    rule = {"FillRule": {
        "Input": meas(measure_name),
        "FillRule": {"linearGradient2": {
            "min": {"color": {"Literal": {"Value": s(ps.SEQ_BLUE[0])}}},
            "max": {"color": {"Literal": {"Value": s(ps.SEQ_BLUE[5])}}},
            "nullColoringStrategy": {"strategy": {"Literal": {"Value": "'asZero'"}}},
        }},
    }}
    return [{"properties": {"backColor": {"solid": {"color": {"expr": rule}}}},
             "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}],
                          "metadata": f"{MEASURES_TABLE}.{measure_name}"}}]


def page_overview():
    p = Page("territory_overview", "Territory overview")
    textbox(p, "title", 20, 8, 600, 64, "Territory overview",
            "Where the Glucora switching opportunity sits across 24 UK sales territories")
    slicers(p)
    p.add("kpis", "cardVisual", 20, 80, 1240, 100, query=roles(Data=[
        proj(meas("Prescribers")), proj(meas("Total Rx")), proj(meas("Brand Share")),
        proj(meas("Expected Switchers")), proj(meas("Tier 1 Prescribers"))]),
        # Display units "None" (1D): show 5,979 rather than the auto-scaled "6K".
        objects={"value": [{"properties": {"labelDisplayUnits": lit("1D")},
                            "selector": {"id": "default"}}]})
    tooltips = [proj(meas("Prescribers")), proj(meas("Brand Share")), proj(meas("Expected Switchers"))]
    if USE_AZURE_MAP:
        p.add("map", "azureMap", 20, 192, 420, 516,
              query=roles(
                  Category=[proj(col("territories", "territory"), active=True)],
                  Y=[proj(col("territories", "latitude"))],
                  X=[proj(col("territories", "longitude"))],
                  Size=[proj(meas("Tier 1 Prescribers"))],
                  Tooltips=tooltips),
              objects={"bubbleLayer": [{"properties": {"show": lit("true"),
                                                       "minBubbleRadius": lit("6L"),
                                                       "maxRadius": lit("28L")}}],
                       "mapControls": [{"properties": {"defaultStyle": lit("'grayscale_light'")}}]},
              vco=title_objs("Tier 1 prescribers by territory", "Bubble size = Tier 1 count"))
    else:
        # Bubble chart on longitude/latitude: a map without a basemap or sign-in. The
        # 420 x 516 frame roughly matches Great Britain's shape at ~54N (cos 54 = 0.59).
        off = lit("false")
        p.add("map", "scatterChart", 20, 192, 420, 516,
              query=roles(
                  Category=[proj(col("territories", "territory"), active=True)],
                  X=[proj(meas("Longitude"))],
                  Y=[proj(meas("Latitude"))],
                  Size=[proj(meas("Tier 1 Prescribers"), display="Tier 1 prescribers")],
                  Tooltips=tooltips),
              objects={
                  "categoryAxis": [{"properties": {"show": off, "gridlineShow": off, "showAxisTitle": off,
                                                   "start": lit("-8.5D"), "end": lit("2.5D")}}],
                  "valueAxis": [{"properties": {"show": off, "gridlineShow": off, "showAxisTitle": off,
                                                "start": lit("49.8D"), "end": lit("58.0D")}}],
                  "categoryLabels": [{"properties": {"show": off}}],
                  "bubbles": [{"properties": {"bubbleSize": lit("-25L")}}],
              },
              vco=title_objs("Tier 1 prescribers by territory",
                             "Territory centres; bubble size = Tier 1 count. Hover for details"))
    p.add("brand_trend", "lineChart", 452, 192, 808, 250,
          query=roles(Category=[proj(col("monthly_share", "month"), display="Month", active=True)],
                      Y=[proj(meas("Glucora Share (monthly)"))]),
          vco=title_objs("Glucora share of scripts by month",
                         "Months 1-9 build the features; months 10-12 are the outcome window"))
    p.add("switchers_by_territory", "clusteredBarChart", 452, 454, 808, 254,
          query=roles(Category=[proj(col("territories", "territory"), display="Territory", active=True)],
                      Y=[proj(meas("Expected Switchers"))]),
          sort=sort_by(meas("Expected Switchers")),
          vco=title_objs("Expected switchers by territory (sum of propensity)"))
    return p


def page_profiling():
    p = Page("prescriber_profiling", "Prescriber profiling")
    textbox(p, "title", 20, 8, 600, 64, "Prescriber profiling",
            "Rx volume vs brand loyalty for every prescriber, coloured by behavioural segment")
    slicers(p)
    p.add("volume_vs_loyalty", "scatterChart", 20, 80, 800, 628,
          query=roles(Category=[proj(col("prescribers", "prescriber_id"), active=True)],
                      Series=[proj(col("prescribers", "segment_name"), display="Segment")],
                      X=[proj(meas("Avg Brand Share"), display="Brand loyalty (target-brand share)")],
                      Y=[proj(meas("Avg Rx Volume"), display="Rx volume (months 1-9)")],
                      Tooltips=[proj(meas("Avg Propensity"), display="Propensity")]),
          vco=title_objs("Rx volume (Y) vs brand loyalty (X)",
                         "Top-right = high-volume loyalists; use the Segment slicer to isolate a tier"))
    # Columns (not bars) so the long segment names wrap under each column instead of truncating.
    p.add("segment_propensity", "clusteredColumnChart", 832, 80, 428, 300,
          query=roles(Category=[proj(col("prescribers", "segment_name"), display="Segment", active=True)],
                      Y=[proj(meas("Avg Propensity"), display="Predicted propensity"),
                         proj(meas("Actual Switch Rate"), display="Actual switch rate")]),
          sort=sort_by(col("prescribers", "segment_name"), "Ascending"),
          objects=no_axis_titles(),
          vco=title_objs("Predicted vs actual switching by segment"))
    p.add("segment_table", "tableEx", 832, 392, 428, 316,
          query=roles(Values=[proj(col("prescribers", "segment_name"), display="Segment"),
                              proj(meas("Prescribers")), proj(meas("Net Sales")),
                              proj(meas("Avg Propensity"), display="Propensity")]),
          sort=sort_by(col("prescribers", "segment_name"), "Ascending"),
          vco=title_objs("Segment summary"))
    return p


def page_calls():
    p = Page("call_guidance", "Call-frequency guidance")
    textbox(p, "title", 20, 8, 600, 64, "Call-frequency guidance",
            "Value band x propensity band sets the call priority; same total calls, re-allocated")
    slicers(p)
    p.add("priority_matrix", "pivotTable", 20, 80, 400, 260,
          query=roles(Rows=[proj(col("prescribers", "value_band"), display="Value band", active=True)],
                      Columns=[proj(col("prescribers", "propensity_band"), display="Propensity band",
                                    active=True)],
                      Values=[proj(meas("Prescribers"))]),
          objects={"values": matrix_gradient("Prescribers")},
          vco=title_objs("Call-priority grid (prescribers)", "High x High = Tier 1"))
    p.add("call_shift", "clusteredColumnChart", 432, 80, 828, 260,
          query=roles(Category=[proj(col("prescribers", "call_priority"), display="Call priority",
                                     active=True)],
                      Y=[proj(meas("Share of Net Sales"), display="Share of net sales"),
                         proj(meas("Share of Calls Today"), display="Share of calls today"),
                         proj(meas("Share of Calls Plan"), display="Share of calls in plan")]),
          sort=sort_by(col("prescribers", "call_priority"), "Ascending"),
          objects=no_axis_titles(),
          vco=title_objs("Calls today vs plan, by priority tier"))
    # Column sets trimmed so both tables fit their frames without horizontal scrolling.
    p.add("territory_calls", "tableEx", 20, 352, 500, 356,
          query=roles(Values=[proj(col("territories", "territory"), display="Territory"),
                              proj(meas("Tier 1 Prescribers"), display="Tier 1"),
                              proj(meas("Current Calls"), display="Calls today"),
                              proj(meas("Recommended Calls"), display="Calls in plan"),
                              proj(meas("Call Change %"), display="Change")]),
          sort=sort_by(meas("Tier 1 Prescribers")),
          vco=title_objs("Call plan by territory"))
    p.add("call_list", "tableEx", 532, 352, 728, 356,
          query=roles(Values=[proj(col("prescribers", "prescriber_id"), display="Prescriber"),
                              proj(col("territories", "territory"), display="Territory"),
                              proj(col("prescribers", "segment_name"), display="Segment"),
                              proj(col("prescribers", "propensity"), display="Propensity"),
                              proj(col("prescribers", "value_decile"), display="Value decile"),
                              proj(col("prescribers", "rep_calls_12m"), display="Calls today"),
                              proj(col("prescribers", "recommended_calls_12m"), display="Calls in plan")]),
          sort=sort_by(col("prescribers", "propensity")),
          filters=tier_filter(),
          vco=title_objs("Tier 1 call list (sorted by propensity)"))
    return p


def theme():
    return {
        "name": "Propensity Engine",
        "dataColors": [c.upper() for c in ps.SERIES],
        "foreground": ps.TEXT, "foregroundNeutralSecondary": ps.TEXT_2,
        "background": "#FFFFFF", "tableAccent": ps.SERIES[0].upper(),
        "good": "#008A17", "neutral": "#F2A600", "bad": "#EC4647",
        "minimum": ps.SEQ_BLUE[0], "center": ps.SEQ_BLUE[2], "maximum": ps.SEQ_BLUE[5],
        "textClasses": {
            "title": {"fontFace": "Segoe UI Semibold", "fontSize": 12, "color": ps.TEXT},
            "label": {"fontFace": "Segoe UI", "fontSize": 10, "color": ps.TEXT_2},
        },
    }


def build_report():
    d = RPT_DIR / "definition"
    write_json(RPT_DIR / ".platform", {
        "$schema": f"{SCHEMA}/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "Report", "displayName": NAME},
        "config": {"version": "2.0", "logicalId": tag("report", NAME)},
    })
    write_json(RPT_DIR / "definition.pbir", {
        "$schema": f"{SCHEMA}/item/report/definitionProperties/2.0.0/schema.json",
        "version": "4.0",
        "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}},
    })
    write_json(d / "version.json", {
        "$schema": f"{SCHEMA}/item/report/definition/versionMetadata/1.0.0/schema.json",
        "version": "2.0.0",
    })
    write_json(d / "report.json", {
        "$schema": f"{SCHEMA}/item/report/definition/report/3.3.0/schema.json",
        "themeCollection": {
            "baseTheme": {"name": "CY24SU10", "reportVersionAtImport": THEME_VERSION, "type": "SharedResources"},
            "customTheme": {"name": "PropensityTheme.json", "reportVersionAtImport": THEME_VERSION,
                            "type": "RegisteredResources"},
        },
        "resourcePackages": [
            {"name": "SharedResources", "type": "SharedResources",
             "items": [{"name": "CY24SU10", "path": "BaseThemes/CY24SU10.json", "type": "BaseTheme"}]},
            {"name": "RegisteredResources", "type": "RegisteredResources",
             "items": [{"name": "PropensityTheme.json", "path": "PropensityTheme.json", "type": "CustomTheme"}]},
        ],
        "settings": {"useStylableVisualContainerHeader": True, "exportDataMode": "AllowSummarized",
                     "defaultDrillFilterOtherVisuals": True, "allowChangeFilterTypes": True,
                     "useEnhancedTooltips": True, "useDefaultAggregateDisplayName": True},
    })
    static = RPT_DIR / "StaticResources"
    (static / "SharedResources" / "BaseThemes").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BASE_THEME_SRC, static / "SharedResources" / "BaseThemes" / "CY24SU10.json")
    write_json(static / "RegisteredResources" / "PropensityTheme.json", theme())

    pages = [page_overview(), page_profiling(), page_calls()]
    write_json(d / "pages" / "pages.json", {
        "$schema": f"{SCHEMA}/item/report/definition/pagesMetadata/1.0.0/schema.json",
        "pageOrder": [p.name for p in pages],
        "activePageName": pages[0].name,
    })
    for p in pages:
        write_json(d / "pages" / p.name / "page.json", {
            "$schema": f"{SCHEMA}/item/report/definition/page/2.0.0/schema.json",
            "name": p.name, "displayName": p.display, "displayOption": "FitToPage",
            "height": 720, "width": 1280,
        })
        for v in p.visuals:
            write_json(d / "pages" / p.name / "visuals" / v["name"] / "visual.json", v)
    return pages


def clean(target):
    """Delete generated files so removed pages/visuals do not linger.

    Only files are deleted; folders are removed when empty and left alone if Windows or
    OneDrive holds a handle on them. Power BI's local cache/settings (.pbi) are kept.
    """
    if not target.exists():
        return
    for f in target.rglob("*"):
        if f.is_file() and ".pbi" not in f.relative_to(target).parts:
            f.unlink()
    for d in sorted((p for p in target.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        if ".pbi" not in d.relative_to(target).parts:
            try:
                d.rmdir()
            except OSError:
                pass


def main():
    clean(SM_DIR)
    clean(RPT_DIR)
    build_semantic_model()
    pages = build_report()
    write_json(PBI_DIR / f"{NAME}.pbip", {
        "$schema": f"{SCHEMA}/pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0",
        "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
        "settings": {"enableAutoRecovery": True},
    })
    n_vis = sum(len(p.visuals) for p in pages)
    print(f"Power BI project written: powerbi/{NAME}.pbip "
          f"({len(TABLES) + 1} tables, {len(MEASURES)} measures, {len(pages)} pages, {n_vis} visuals)")
    print(f"DataFolder parameter -> {POWERBI.resolve()}")


if __name__ == "__main__":
    main()
