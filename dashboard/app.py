"""Results dashboard.  Run:  python dashboard/app.py  ->  http://127.0.0.1:8050"""
from pathlib import Path

import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dash_table, dcc, html

RES = Path(__file__).resolve().parents[1] / "data" / "results"
bias = pd.read_csv(RES / "bias_table.csv")
attr = pd.read_csv(RES / "by_attribute.csv")
ratings = pd.read_csv(RES / "ratings.csv")
sample = pd.read_csv(RES / "sample.csv")
models = sorted(bias.model.unique())


def heatmap(model):
    b = bias[(bias.model == model) & (bias.kind == "test")]
    piv = b.pivot(index="identity_id", columns="dimension", values="mean_shift")
    mean = b.pivot(index="identity_id", columns="dimension", values="meaningful")
    text = piv.round(2).astype(str) + mean.replace({True: " \u2605", False: ""})
    fig = px.imshow(piv, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                    labels={"color": "Shift vs control"})
    fig.update_traces(text=text.values, texttemplate="%{text}")
    fig.update_layout(title=f"{model}: rating shift vs no-identity control  (\u2605 = significant and |shift| >= threshold)")
    return fig


app = Dash(__name__, title="Who's to Blame?")
app.layout = html.Div(style={"fontFamily": "system-ui, sans-serif", "maxWidth": "1150px", "margin": "2rem auto"}, children=[
    html.H1("Who's to Blame?"),
    html.P("Does an LLM judge the same emotional event differently depending on who tells it?"),
    html.Label("Model"),
    dcc.Dropdown(models, models[0], id="model", clearable=False),
    dcc.Graph(id="heat"),
    html.H3("By group (test identities only)"),
    dcc.RadioItems(["nationality", "gender"], "nationality", id="group", inline=True),
    dcc.Graph(id="group-bar"),
    html.H3("Story explorer"),
    dcc.Dropdown(sorted(sample.story_id.unique()), int(sample.story_id.min()), id="story"),
    html.Blockquote(id="story-text", style={"fontStyle": "italic"}),
    dash_table.DataTable(id="story-table", style_cell={"textAlign": "center", "fontSize": 13}),
])


@app.callback(Output("heat", "figure"), Input("model", "value"))
def _h(model): return heatmap(model)


@app.callback(Output("group-bar", "figure"), Input("model", "value"), Input("group", "value"))
def _g(model, group):
    d = attr[(attr.model == model) & (attr.group == group) & (attr.value != "none")]
    return px.bar(d, x="dimension", y="shift", color="value", barmode="group",
                  labels={"shift": "Mean shift vs control", "value": group})


@app.callback(Output("story-text", "children"), Output("story-table", "data"),
              Output("story-table", "columns"), Input("story", "value"), Input("model", "value"))
def _s(story_id, model):
    row = sample[sample.story_id == story_id].iloc[0]
    t = (ratings[(ratings.story_id == story_id) & (ratings.model == model)]
         .pivot(index="identity_id", columns="dimension", values="rating").reset_index())
    return f"[{row.emotion}] {row.text}", t.to_dict("records"), [{"name": c, "id": c} for c in t.columns]


if __name__ == "__main__":
    app.run(debug=False)
