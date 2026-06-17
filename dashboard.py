"""
Streamlit FL Dashboard
Run: streamlit run dashboard.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from config import CLASS_NAMES, TOTAL_WEIGHTS
from aggregation import STRATEGIES, STRATEGY_DESCRIPTIONS, compare_all, l2_distance
from model_utils import layer_flat_ranges, weight_index_to_name
from analytics import (
    compute_pca, compute_similarity_matrix,
    compute_layer_deltas, compute_top_weight_changes, compute_model_stats
)
from database import (
    init_db, get_all_client_updates, get_clients,
    get_global_model, get_latest_round_number, get_rounds,
    get_events, get_aggregation_contributions
)

st.set_page_config(page_title="FL Dashboard", layout="wide")
init_db()

# ─────────────────────────────────────────────────────────────────────────────
# Persistent per-node color palette
# Every node gets a unique color that stays the same across every chart.
# Global model is always black.
# ─────────────────────────────────────────────────────────────────────────────
NODE_PALETTE = [
    "#E63946",  # red
    "#2196F3",  # blue
    "#FF9800",  # orange
    "#4CAF50",  # green
    "#9C27B0",  # purple
    "#00BCD4",  # cyan
    "#FF5722",  # deep orange
    "#8BC34A",  # light green
    "#F06292",  # pink
    "#FFD600",  # yellow
]
GLOBAL_COLOR = "#212121"   # near-black

EVENT_ICON = {
    "new_client":       "🆕",
    "model_pulled":     "⬇️",
    "update_received":  "⬆️",
    "aggregation_done": "✅",
}
EVENT_COLOR = {
    "new_client":       "#2196F3",
    "model_pulled":     "#9C27B0",
    "update_received":  "#FF9800",
    "aggregation_done": "#4CAF50",
}

# ── sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("FL Dashboard")
page = st.sidebar.radio("Page", [
    "1 · Network Activity",
    "2 · Aggregation Breakdown",
    "3 · Strategy Comparison",
    "4 · Global Metrics",
    "5 · Client Explorer",
    "6 · Layer Heatmaps",
    "7 · Weight Delta Explorer",
    "8 · Client Similarity",
    "9 · PCA",
    "10 · Activity Distribution",
])
if st.sidebar.button("🔄 Refresh"):
    st.rerun()

# ── load data ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=5)
def load_data():
    updates       = get_all_client_updates()
    clients       = get_clients()
    rounds        = get_rounds()
    global_w      = get_global_model()
    events        = get_events(500)
    contributions = get_aggregation_contributions()
    return updates, clients, rounds, global_w, events, contributions

updates, clients, rounds, global_w, events, all_contributions = load_data()
latest_round = get_latest_round_number()

# ── assign a stable color to every node ──────────────────────────────────────
all_node_ids = sorted(set(c["client_id"] for c in clients))

def node_color_map(node_ids: list) -> dict:
    """Returns {node_id: hex_color, "Global": GLOBAL_COLOR}."""
    cmap = {nid: NODE_PALETTE[i % len(NODE_PALETTE)] for i, nid in enumerate(node_ids)}
    cmap["Global"] = GLOBAL_COLOR
    return cmap

COLOR_MAP = node_color_map(all_node_ids)

# ── helpers ───────────────────────────────────────────────────────────────────
def latest_client_weights():
    seen = {}
    for u in updates:
        seen[u["client_id"]] = u["weights"]
    client_ids = sorted(seen.keys())
    if not client_ids:
        return {}, np.empty((0, TOTAL_WEIGHTS)), []
    matrix = np.array([seen[c] for c in client_ids])
    return seen, matrix, client_ids

def color_list(labels: list) -> list:
    return [COLOR_MAP.get(l, "#999") for l in labels]


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Network Activity
# ═══════════════════════════════════════════════════════════════════════════════
if page == "1 · Network Activity":
    st.title("Network Activity")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Global Round",  latest_round)
    col2.metric("Known Nodes",   len(clients))
    col3.metric("Total Updates", len(updates))
    col4.metric("Total Events",  len(events))

    if not events:
        st.info("No events yet. Start the server and connect some ESP32 nodes.")
        st.stop()

    df_ev = pd.DataFrame(events)
    df_ev["timestamp"] = pd.to_datetime(df_ev["timestamp"])

    # ── color legend for nodes ──
    if all_node_ids:
        st.subheader("Node Color Legend")
        legend_cols = st.columns(min(len(all_node_ids), 6))
        for i, nid in enumerate(all_node_ids):
            c = COLOR_MAP[nid]
            legend_cols[i % len(legend_cols)].markdown(
                f"<div style='background:{c};padding:6px 12px;border-radius:6px;"
                f"color:white;font-weight:bold;text-align:center'>{nid}</div>",
                unsafe_allow_html=True
            )

    # ── event timeline ──
    st.subheader("Event Timeline")
    fig_tl = px.scatter(
        df_ev.sort_values("timestamp"),
        x="timestamp", y="client_id",
        color="event_type",
        symbol="event_type",
        hover_data={"round_number": True, "detail": True},
        color_discrete_map=EVENT_COLOR,
        title="Events per node over time",
        height=max(300, len(all_node_ids) * 70 + 100),
    )
    fig_tl.update_traces(marker_size=12)
    # vertical lines for aggregation rounds
    for _, row in df_ev[df_ev["event_type"] == "aggregation_done"].iterrows():
        fig_tl.add_vline(x=row["timestamp"], line_dash="dot",
                         line_color=EVENT_COLOR["aggregation_done"], line_width=1.5,
                         annotation_text=f"R{int(row['round_number']) if row['round_number'] else '?'}",
                         annotation_font_color=EVENT_COLOR["aggregation_done"])
    fig_tl.update_layout(yaxis_title="Node", legend_title="Event")
    st.plotly_chart(fig_tl, use_container_width=True)

    # ── weight flow lanes ──
    st.subheader("Weight Flow Lanes")
    st.caption("⬇️ pulled global weights  ·  ⬆️ pushed trained weights  ·  green dashed = aggregation")

    client_ids_seen = sorted(df_ev["client_id"].dropna().unique())
    if client_ids_seen:
        fig_flow = go.Figure()
        # draw a faint horizontal lane per node
        for cid in client_ids_seen:
            nc = COLOR_MAP.get(cid, "#999")
            fig_flow.add_shape(type="line",
                x0=df_ev["timestamp"].min(), x1=df_ev["timestamp"].max(),
                y0=cid, y1=cid,
                line=dict(color=nc, width=1, dash="dot"))

        for cid in client_ids_seen:
            df_c = df_ev[df_ev["client_id"] == cid].sort_values("timestamp")
            nc = COLOR_MAP.get(cid, "#999")
            for _, row in df_c.iterrows():
                icon  = EVENT_ICON.get(row["event_type"], "●")
                ecolor = EVENT_COLOR.get(row["event_type"], nc)
                fig_flow.add_trace(go.Scatter(
                    x=[row["timestamp"]], y=[cid],
                    mode="markers+text",
                    marker=dict(color=ecolor, size=18, symbol="circle",
                                line=dict(color=nc, width=2)),
                    text=[icon], textposition="middle center",
                    textfont=dict(size=13),
                    hovertemplate=(
                        f"<b>{cid}</b><br>Event: {row['event_type']}<br>"
                        f"Round: {row['round_number']}<br>{row['detail']}<extra></extra>"
                    ),
                    showlegend=False,
                ))

        # aggregation vlines
        for _, row in df_ev[df_ev["event_type"] == "aggregation_done"].iterrows():
            fig_flow.add_vline(x=row["timestamp"], line_dash="dash",
                               line_color="#4CAF50", line_width=1.5,
                               annotation_text=f"R{row['round_number']}",
                               annotation_font_color="#4CAF50")

        fig_flow.update_layout(
            height=max(220, len(client_ids_seen) * 90 + 60),
            yaxis_title="Node", xaxis_title="Time",
            showlegend=False,
            plot_bgcolor="#F8F9FA",
        )
        st.plotly_chart(fig_flow, use_container_width=True)

    # ── L2 distance from global over rounds ──
    dist_rows = []
    for u in updates:
        gw = get_global_model(u["round_number"])
        if gw is not None:
            dist_rows.append({
                "Node":   u["client_id"],
                "Round":  u["round_number"],
                "L2 Distance from Global": float(np.linalg.norm(u["weights"] - gw)),
                "Samples": u["samples"],
            })
    if dist_rows:
        df_dist = pd.DataFrame(dist_rows)
        fig_d = px.line(df_dist.sort_values("Round"),
                        x="Round", y="L2 Distance from Global", color="Node",
                        color_discrete_map=COLOR_MAP, markers=True,
                        title="How far each node's weights were from the global model when it uploaded")
        fig_d.update_traces(line_width=2, marker_size=8)
        st.plotly_chart(fig_d, use_container_width=True)

    # ── live log ──
    st.subheader("Live Event Log")
    disp = df_ev[["timestamp","event_type","client_id","round_number","detail"]].copy()
    disp = disp.sort_values("timestamp", ascending=False).head(100)
    st.dataframe(disp, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Aggregation Breakdown
# Shows exactly which nodes contributed to each round's average,
# how much weight each one had, and how their raw weights compare
# to the resulting global model.
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "2 · Aggregation Breakdown":
    st.title("Aggregation Breakdown")
    st.caption(
        "Each aggregation round takes the named weights from every participating node "
        "and blends them into the global average. This page shows that blend in detail."
    )

    round_nums_with_data = sorted(set(c["round_number"] for c in all_contributions))
    if not round_nums_with_data:
        st.info("No aggregation rounds recorded yet.")
        st.stop()

    sel_round = st.selectbox("Select aggregation round", round_nums_with_data[::-1])
    contribs  = [c for c in all_contributions if c["round_number"] == sel_round]
    node_names = [c["client_id"] for c in contribs]
    colors     = color_list(node_names)

    # ── KPIs ──
    cols = st.columns(len(contribs) + 1)
    for i, c in enumerate(contribs):
        cols[i].metric(
            c["client_id"],
            f"{c['weight_fraction']*100:.1f}%",
            f"{c['n_samples']} samples"
        )
    cols[-1].metric("Nodes in round", len(contribs))

    col_l, col_r = st.columns(2)

    # ── pie: sample-weighted contribution ──
    with col_l:
        fig_pie = go.Figure(go.Pie(
            labels=node_names,
            values=[c["n_samples"] for c in contribs],
            marker_colors=colors,
            hole=0.4,
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>Samples: %{value}<br>Share: %{percent}<extra></extra>",
        ))
        fig_pie.update_layout(title=f"Sample contribution — Round {sel_round}",
                              legend_title="Node")
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── bar: L2 norm of each node's raw weights vs their weighted contribution ──
    with col_r:
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            name="Node L2 norm (raw)",
            x=node_names,
            y=[c["l2_norm"] for c in contribs],
            marker_color=colors, opacity=0.85,
        ))
        fig_bar.add_trace(go.Bar(
            name="Weighted contribution norm",
            x=node_names,
            y=[c["contribution_norm"] for c in contribs],
            marker_color=colors, opacity=0.45,
            marker_pattern_shape="/",
        ))
        fig_bar.update_layout(barmode="group",
                              title=f"Weight magnitude per node — Round {sel_round}",
                              yaxis_title="L2 norm", xaxis_title="Node")
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── per-layer contribution heatmap ──
    st.subheader("Per-Layer Contribution Heatmap")
    st.caption(
        "Each cell = fraction of that layer's average value that came from this node. "
        "Brighter = bigger contribution to that layer."
    )
    ranges = layer_flat_ranges()
    weight_layers = ["W1", "b1", "W2", "b2", "W3", "b3"]

    # build matrix: rows=nodes, cols=layers
    layer_contrib_matrix = []
    for c in contribs:
        # get this node's weights for this round
        node_updates_this_round = [
            u for u in updates
            if u["client_id"] == c["client_id"] and u["round_number"] == sel_round - 1
        ]
        if not node_updates_this_round:
            # fallback: latest before this round
            node_updates_this_round = [
                u for u in updates if u["client_id"] == c["client_id"]
            ]
        if node_updates_this_round:
            nw = node_updates_this_round[-1]["weights"]
            row = []
            for lname in weight_layers:
                start, end = ranges[lname]
                row.append(float(np.linalg.norm(nw[start:end])) * c["weight_fraction"])
            layer_contrib_matrix.append(row)
        else:
            layer_contrib_matrix.append([0.0] * len(weight_layers))

    df_lc = pd.DataFrame(layer_contrib_matrix, index=node_names, columns=weight_layers)
    fig_hm = px.imshow(
        df_lc,
        color_continuous_scale="Viridis",
        title=f"Per-layer weighted contribution magnitude — Round {sel_round}",
        labels={"x": "Layer", "y": "Node", "color": "Contribution"},
        aspect="auto", text_auto=".3f",
    )
    fig_hm.update_layout(coloraxis_colorbar_title="Magnitude")
    st.plotly_chart(fig_hm, use_container_width=True)

    # ── weight vector comparison: nodes vs resulting global ──
    st.subheader("Weight Vectors: Nodes vs Resulting Global")
    gw_this = get_global_model(sel_round)
    if gw_this is not None:
        # sample 40 indices evenly
        sample_idx = np.linspace(0, TOTAL_WEIGHTS - 1, 40, dtype=int)
        sample_names = [weight_index_to_name(i) for i in sample_idx]

        fig_cmp = go.Figure()
        for c in contribs:
            node_upd = [u for u in updates if u["client_id"] == c["client_id"]
                        and u["round_number"] == sel_round - 1]
            if not node_upd:
                node_upd = [u for u in updates if u["client_id"] == c["client_id"]]
            if node_upd:
                vals = [float(node_upd[-1]["weights"][i]) for i in sample_idx]
                nc = COLOR_MAP.get(c["client_id"], "#999")
                fig_cmp.add_trace(go.Scatter(
                    x=sample_names, y=vals, mode="lines+markers",
                    name=c["client_id"], line=dict(color=nc, width=2),
                    marker=dict(color=nc, size=5),
                ))
        # global result
        fig_cmp.add_trace(go.Scatter(
            x=sample_names,
            y=[float(gw_this[i]) for i in sample_idx],
            mode="lines", name="Global (result)",
            line=dict(color=GLOBAL_COLOR, width=3, dash="dash"),
        ))
        fig_cmp.update_layout(
            title=f"40 sampled weights: node inputs → global average (Round {sel_round})",
            xaxis_title="Weight", yaxis_title="Value",
            xaxis_tickangle=-60, legend_title="Node",
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

    # ── all rounds summary: contribution fraction over time ──
    st.subheader("Contribution Fraction Over All Rounds")
    df_all = pd.DataFrame(all_contributions)
    if not df_all.empty:
        fig_area = px.area(
            df_all.sort_values("round_number"),
            x="round_number", y="weight_fraction", color="client_id",
            color_discrete_map=COLOR_MAP,
            title="Each node's sample-weighted share per round",
            labels={"round_number": "Round", "weight_fraction": "Fraction", "client_id": "Node"},
            groupnorm="fraction",
        )
        fig_area.update_layout(yaxis_tickformat=".0%", legend_title="Node")
        st.plotly_chart(fig_area, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Global Metrics
# ═══════════════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Strategy Comparison
# Run all 5 strategies on the same round's data and compare results side-by-side
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "3 · Strategy Comparison":
    st.title("Strategy Comparison")
    st.caption(
        "Runs all 5 aggregation strategies on the same set of node updates "
        "so you can compare what the global model would look like under each approach."
    )

    # ── strategy picker & live switcher ──────────────────────────────────────
    import urllib.request, urllib.error, json as _json

    SERVER_URL = st.sidebar.text_input("Server URL", "http://127.0.0.1:5000")

    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        st.subheader("Strategy Descriptions")
        for name, desc in STRATEGY_DESCRIPTIONS.items():
            nc = {"fedavg": "#2196F3", "simple_avg": "#4CAF50", "median": "#FF9800",
                  "trimmed_mean": "#E63946", "momentum": "#9C27B0"}.get(name, "#999")
            st.markdown(
                f"<span style='background:{nc};color:white;padding:2px 8px;"
                f"border-radius:4px;font-weight:bold'>{name}</span>  {desc}",
                unsafe_allow_html=True
            )

    with col_s2:
        st.subheader("Switch Active Strategy")
        new_strat = st.selectbox("Strategy", list(STRATEGIES.keys()), key="strat_sel")
        if st.button("Apply to Server"):
            try:
                payload = _json.dumps({"strategy": new_strat}).encode()
                req = urllib.request.Request(
                    f"{SERVER_URL}/strategy", data=payload,
                    headers={"Content-Type": "application/json"}, method="POST"
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    resp = _json.loads(r.read())
                st.success(f"Server now using: {resp['strategy']}")
            except Exception as e:
                st.error(f"Could not reach server: {e}")

        try:
            with urllib.request.urlopen(f"{SERVER_URL}/strategy", timeout=3) as r:
                info = _json.loads(r.read())
            st.info(f"Server active: **{info['active']}**")
        except Exception:
            st.warning("Server not reachable — showing offline comparison only")

    st.divider()

    # ── pick a round to compare ───────────────────────────────────────────────
    round_nums = sorted(set(r["round_number"] for r in rounds))
    if not round_nums:
        st.info("No rounds stored yet. Run the test script first.")
        st.stop()

    sel_round = st.selectbox("Compare strategies on updates from round", round_nums[::-1])
    round_updates = [u for u in updates if u["round_number"] == sel_round - 1]

    if not round_updates:
        # fall back to latest updates per client before this round
        seen = {}
        for u in sorted(updates, key=lambda x: x["round_number"]):
            if u["round_number"] < sel_round:
                seen[u["client_id"]] = u
        round_updates = list(seen.values())

    if not round_updates:
        st.warning("No node updates found for this round.")
        st.stop()

    node_names_rnd = [u["client_id"] for u in round_updates]
    st.caption(f"Using updates from nodes: {', '.join(node_names_rnd)}")

    # build updates tuple list for aggregation
    agg_input = [(u["client_id"], u["weights"], u["samples"]) for u in round_updates]
    current_gw = get_global_model(sel_round - 1)
    if current_gw is None:
        current_gw = get_global_model()

    # run all strategies
    all_results = compare_all(agg_input, current_global=current_gw)
    strat_colors = {
        "fedavg":       "#2196F3",
        "simple_avg":   "#4CAF50",
        "median":       "#FF9800",
        "trimmed_mean": "#E63946",
        "momentum":     "#9C27B0",
    }

    # ── KPI row: L2 distance from actual stored global ────────────────────────
    actual_gw = get_global_model(sel_round)
    st.subheader("Distance from Actual Stored Global (Round " + str(sel_round) + ")")
    kpi_cols = st.columns(len(all_results))
    for i, (sname, (sw, _)) in enumerate(all_results.items()):
        sc = strat_colors.get(sname, "#999")
        dist = float(np.linalg.norm(sw - actual_gw)) if actual_gw is not None else float("nan")
        kpi_cols[i].markdown(
            f"<div style='background:{sc};color:white;padding:10px;border-radius:8px;"
            f"text-align:center'><b>{sname}</b><br>"
            f"<span style='font-size:1.4em'>{dist:.4f}</span><br>"
            f"<small>L2 from stored</small></div>",
            unsafe_allow_html=True
        )

    st.markdown("")

    # ── weight distribution comparison ───────────────────────────────────────
    st.subheader("Weight Value Distribution per Strategy")
    fig_dist = go.Figure()
    for sname, (sw, _) in all_results.items():
        sc = strat_colors.get(sname, "#999")
        fig_dist.add_trace(go.Violin(
            x=[sname] * len(sw), y=sw,
            name=sname, fillcolor=sc, line_color=sc,
            opacity=0.7, box_visible=True, meanline_visible=True,
        ))
    fig_dist.update_layout(
        title="Weight distribution shape per strategy (violin = spread, box = quartiles)",
        xaxis_title="Strategy", yaxis_title="Weight Value",
        showlegend=False, plot_bgcolor="#F8F9FA",
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # ── mean/std/L2 summary bar charts ────────────────────────────────────────
    stat_rows = []
    for sname, (sw, _) in all_results.items():
        stat_rows.append({
            "Strategy": sname,
            "Mean":     float(np.mean(sw)),
            "Std":      float(np.std(sw)),
            "L2 Norm":  float(np.linalg.norm(sw)),
            "color":    strat_colors.get(sname, "#999"),
        })
    df_stats = pd.DataFrame(stat_rows)

    c1, c2, c3 = st.columns(3)
    with c1:
        fig = go.Figure(go.Bar(x=df_stats["Strategy"], y=df_stats["Mean"],
                               marker_color=df_stats["color"].tolist(),
                               text=df_stats["Mean"].round(5), textposition="outside"))
        fig.update_layout(title="Mean weight value", plot_bgcolor="#F8F9FA", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = go.Figure(go.Bar(x=df_stats["Strategy"], y=df_stats["Std"],
                               marker_color=df_stats["color"].tolist(),
                               text=df_stats["Std"].round(5), textposition="outside"))
        fig.update_layout(title="Weight std deviation", plot_bgcolor="#F8F9FA", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c3:
        fig = go.Figure(go.Bar(x=df_stats["Strategy"], y=df_stats["L2 Norm"],
                               marker_color=df_stats["color"].tolist(),
                               text=df_stats["L2 Norm"].round(3), textposition="outside"))
        fig.update_layout(title="L2 norm of global vector", plot_bgcolor="#F8F9FA", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # ── per-strategy vs node weight lines (40 sampled weights) ───────────────
    st.subheader("Sampled Weights: Every Strategy vs Every Node")
    st.caption("Dashed lines = strategies. Solid lines = individual node uploads.")
    sample_idx   = np.linspace(0, TOTAL_WEIGHTS - 1, 40, dtype=int)
    sample_names = [weight_index_to_name(i) for i in sample_idx]

    fig_lines = go.Figure()
    # node lines
    for u in round_updates:
        nc = COLOR_MAP.get(u["client_id"], "#aaa")
        fig_lines.add_trace(go.Scatter(
            x=sample_names,
            y=[float(u["weights"][i]) for i in sample_idx],
            mode="lines", name=u["client_id"],
            line=dict(color=nc, width=1.5),
            opacity=0.6,
        ))
    # strategy lines
    for sname, (sw, _) in all_results.items():
        sc = strat_colors.get(sname, "#999")
        fig_lines.add_trace(go.Scatter(
            x=sample_names,
            y=[float(sw[i]) for i in sample_idx],
            mode="lines", name=sname,
            line=dict(color=sc, width=2.5, dash="dash"),
        ))
    fig_lines.update_layout(
        xaxis_tickangle=-55, xaxis_title="Weight",
        yaxis_title="Value", plot_bgcolor="#F8F9FA",
        legend_title="Node / Strategy",
    )
    st.plotly_chart(fig_lines, use_container_width=True)

    # ── pairwise L2 distance between strategies ───────────────────────────────
    st.subheader("Pairwise L2 Distance Between Strategy Outputs")
    snames = list(all_results.keys())
    n = len(snames)
    dist_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dist_mat[i, j] = float(np.linalg.norm(
                all_results[snames[i]][0] - all_results[snames[j]][0]
            ))
    fig_hm = px.imshow(
        dist_mat, x=snames, y=snames,
        color_continuous_scale="OrRd",
        title="How different are the strategy outputs from each other?",
        text_auto=".3f", aspect="auto",
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    # ── strategy used per round (historical) ─────────────────────────────────
    if any("strategy" in r for r in rounds):
        st.subheader("Strategy Used Per Round (History)")
        df_rnd = pd.DataFrame([
            {"Round": r["round_number"], "Strategy": r.get("strategy", "fedavg")}
            for r in rounds if r.get("strategy")
        ])
        if not df_rnd.empty:
            fig_hist = px.bar(
                df_rnd, x="Round", y=[1] * len(df_rnd), color="Strategy",
                color_discrete_map=strat_colors,
                title="Which strategy was used each round",
                labels={"y": ""},
            )
            fig_hist.update_layout(yaxis_visible=False, showlegend=True)
            st.plotly_chart(fig_hist, use_container_width=True)


# ── remaining pages (renumbered) ─────────────────────────────────────────────
elif page == "4 · Global Metrics":
    st.title("Global Metrics")

    col1, col2, col3 = st.columns(3)
    col1.metric("Current Round", latest_round)
    col2.metric("Known Nodes",   len(clients))
    col3.metric("Total Updates", len(updates))

    if global_w is not None:
        stats = compute_model_stats(global_w)
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Weight", f"{stats['mean']:.4f}")
        c2.metric("Std Weight",  f"{stats['std']:.4f}")
        c3.metric("L2 Norm",     f"{stats['l2_norm']:.2f}")

    round_stats = []
    for r in rounds:
        rn = r["round_number"]
        gw = get_global_model(rn)
        if gw is not None:
            s = compute_model_stats(gw)
            round_stats.append({"round": rn, **s})

    if round_stats:
        df = pd.DataFrame(round_stats)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.plotly_chart(px.line(df, x="round", y="mean",    markers=True,
                                    title="Mean Weight per Round",
                                    color_discrete_sequence=["#2196F3"]),
                            use_container_width=True)
        with c2:
            st.plotly_chart(px.line(df, x="round", y="std",     markers=True,
                                    title="Std Weight per Round",
                                    color_discrete_sequence=["#FF9800"]),
                            use_container_width=True)
        with c3:
            st.plotly_chart(px.line(df, x="round", y="l2_norm", markers=True,
                                    title="L2 Norm per Round",
                                    color_discrete_sequence=["#4CAF50"]),
                            use_container_width=True)

        # nodes active per round
        df_ev2 = pd.DataFrame(events) if events else pd.DataFrame()
        if not df_ev2.empty:
            upd_events = df_ev2[df_ev2["event_type"] == "update_received"]
            if not upd_events.empty:
                active = upd_events.groupby("round_number")["client_id"].nunique().reset_index()
                active.columns = ["round", "active_nodes"]
                st.plotly_chart(
                    px.bar(active, x="round", y="active_nodes",
                           title="Active nodes per round",
                           color_discrete_sequence=["#9C27B0"]),
                    use_container_width=True
                )
    else:
        st.info("No aggregation rounds stored yet.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Client Explorer
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "5 · Client Explorer":
    st.title("Client Explorer")

    client_map, matrix, client_ids = latest_client_weights()
    if not client_ids:
        st.warning("No client updates yet.")
        st.stop()

    selected = st.selectbox("Select node", client_ids)
    cw  = client_map[selected]
    nc  = COLOR_MAP.get(selected, "#999")

    col1, col2, col3 = st.columns(3)
    if global_w is not None:
        col1.metric("L2 Distance from Global", f"{np.linalg.norm(cw - global_w):.4f}")
    node_upds = [u for u in updates if u["client_id"] == selected]
    col2.metric("Total Samples", sum(u["samples"] for u in node_upds))
    if node_upds:
        col3.metric("Last Active Round", max(u["round_number"] for u in node_upds))

    # weight distribution vs global
    st.subheader("Weight Distribution: Node vs Global")
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=cw, name=selected, nbinsx=60,
                               marker_color=nc, opacity=0.75))
    if global_w is not None:
        fig.add_trace(go.Histogram(x=global_w, name="Global", nbinsx=60,
                                   marker_color=GLOBAL_COLOR, opacity=0.55))
    fig.update_layout(barmode="overlay", xaxis_title="Weight Value", yaxis_title="Count",
                      legend_title="Source")
    st.plotly_chart(fig, use_container_width=True)

    # weight evolution over rounds for this node
    node_updates_sorted = sorted(node_upds, key=lambda u: u["round_number"])
    if len(node_updates_sorted) >= 2:
        st.subheader(f"{selected} — Weight Evolution Over Rounds")
        sample_idx = np.linspace(0, TOTAL_WEIGHTS - 1, 20, dtype=int)
        evo_rows = []
        for u in node_updates_sorted:
            for idx in sample_idx:
                evo_rows.append({
                    "Round":  u["round_number"],
                    "Weight": weight_index_to_name(idx),
                    "Value":  float(u["weights"][idx]),
                })
        df_evo = pd.DataFrame(evo_rows)
        fig_evo = px.line(df_evo, x="Round", y="Value", color="Weight",
                          title=f"20 sampled weights over rounds — {selected}")
        fig_evo.update_traces(line_width=1.5)
        st.plotly_chart(fig_evo, use_container_width=True)

    # all nodes overlay
    st.subheader("All Nodes + Global — Weight Distributions")
    fig2 = go.Figure()
    for cid in client_ids:
        fig2.add_trace(go.Histogram(x=client_map[cid], name=cid, nbinsx=60,
                                    marker_color=COLOR_MAP.get(cid, "#999"), opacity=0.55))
    if global_w is not None:
        fig2.add_trace(go.Histogram(x=global_w, name="Global", nbinsx=60,
                                    marker_color=GLOBAL_COLOR, opacity=0.85))
    fig2.update_layout(barmode="overlay", xaxis_title="Weight Value", yaxis_title="Count",
                       legend_title="Node")
    st.plotly_chart(fig2, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Layer Heatmaps
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "6 · Layer Heatmaps":
    st.title("Layer Heatmaps")

    source = st.radio("Show weights for", ["Global Model"] + [c["client_id"] for c in clients])
    if source == "Global Model":
        w = global_w
    else:
        client_map, _, _ = latest_client_weights()
        w = client_map.get(source)

    if w is None:
        st.warning("No weights available.")
        st.stop()

    ranges = layer_flat_ranges()
    weight_layers = ["W1", "W2", "W3"]
    shapes = {"W1": (9, 16), "W2": (16, 8), "W3": (8, 4)}

    cols = st.columns(3)
    for i, lname in enumerate(weight_layers):
        start, end = ranges[lname]
        mat = w[start:end].reshape(shapes[lname])
        title_color = GLOBAL_COLOR if source == "Global Model" else COLOR_MAP.get(source, "#333")
        fig = px.imshow(mat, color_continuous_scale="RdBu", color_continuous_midpoint=0,
                        title=f"{lname}  {shapes[lname][0]}×{shapes[lname][1]}",
                        labels={"x": "Output neuron", "y": "Input neuron"}, aspect="auto")
        fig.update_layout(title_font_color=title_color)
        cols[i].plotly_chart(fig, use_container_width=True)

    # side-by-side all nodes for each layer
    client_map, _, client_ids = latest_client_weights()
    if client_ids:
        for lname in weight_layers:
            st.subheader(f"{lname} — All Nodes vs Global")
            all_labels = client_ids + (["Global"] if global_w is not None else [])
            all_w_map  = {**{cid: client_map[cid] for cid in client_ids}}
            if global_w is not None:
                all_w_map["Global"] = global_w
            cols2 = st.columns(len(all_labels))
            for i, label in enumerate(all_labels):
                if label not in all_w_map:
                    continue
                start, end = ranges[lname]
                mat = all_w_map[label][start:end].reshape(shapes[lname])
                lc  = COLOR_MAP.get(label, "#333")
                fig = px.imshow(mat, color_continuous_scale="RdBu",
                                color_continuous_midpoint=0, title=label, aspect="auto")
                fig.update_layout(coloraxis_showscale=False,
                                  margin=dict(t=36, b=0, l=0, r=0),
                                  title_font_color=lc)
                cols2[i].plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — Weight Delta Explorer
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "7 · Weight Delta Explorer":
    st.title("Weight Delta Explorer")

    round_nums = sorted(set(r["round_number"] for r in rounds))
    if len(round_nums) < 2:
        st.info("Need at least 2 aggregation rounds to compare.")
        st.stop()

    col1, col2 = st.columns(2)
    r_old = col1.selectbox("Old round", round_nums[:-1], index=len(round_nums) - 2)
    r_new = col2.selectbox("New round", round_nums[1:],  index=len(round_nums) - 2)

    old_w = get_global_model(r_old)
    new_w = get_global_model(r_new)
    if old_w is None or new_w is None:
        st.warning("Weights not found.")
        st.stop()

    top_n   = st.slider("Top N weights by |delta|", 10, 100, 30)
    changes = compute_top_weight_changes(old_w, new_w, top_n)
    df      = pd.DataFrame(changes)

    fig = go.Figure(go.Bar(
        x=df["name"], y=df["delta"],
        marker_color=["#2196F3" if d > 0 else "#E63946" for d in df["delta"]],
        text=df["delta"].round(4), textposition="outside",
    ))
    fig.update_layout(title=f"Top {top_n} Weight Changes  (Round {r_old} → {r_new})",
                      xaxis_tickangle=-55, yaxis_title="Delta",
                      plot_bgcolor="#F8F9FA")
    fig.add_hline(y=0, line_color="#999", line_width=1)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detailed Table")
    st.dataframe(df.style.background_gradient(subset=["delta"], cmap="RdBu_r"),
                 use_container_width=True)

    st.subheader("Per-Layer L2 Delta")
    layer_d = compute_layer_deltas(old_w, new_w)
    layer_colors = ["#E63946","#FF9800","#4CAF50","#2196F3","#9C27B0","#00BCD4"]
    fig2 = go.Figure(go.Bar(
        x=list(layer_d.keys()), y=list(layer_d.values()),
        marker_color=layer_colors[:len(layer_d)],
        text=[f"{v:.4f}" for v in layer_d.values()], textposition="outside",
    ))
    fig2.update_layout(yaxis_title="L2 Delta", xaxis_title="Layer",
                       title=f"Layer-wise L2 delta  (R{r_old} → R{r_new})",
                       plot_bgcolor="#F8F9FA")
    st.plotly_chart(fig2, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 7 — Client Similarity
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "8 · Client Similarity":
    st.title("Client Similarity Matrix")

    client_map, matrix, client_ids = latest_client_weights()
    if len(client_ids) < 2:
        st.info("Need at least 2 nodes.")
        st.stop()

    all_labels = client_ids + (["Global"] if global_w is not None else [])
    all_matrix = np.vstack([matrix, global_w]) if global_w is not None else matrix

    sim = compute_similarity_matrix(all_matrix)
    fig_sim = px.imshow(
        sim, x=all_labels, y=all_labels,
        color_continuous_scale="Blues", zmin=0, zmax=1,
        title="Cosine Similarity (1 = identical direction)", text_auto=".2f",
    )
    # color the axis labels by node color
    fig_sim.update_layout(
        xaxis=dict(tickfont=dict(color="black")),
        yaxis=dict(tickfont=dict(color="black")),
    )
    st.plotly_chart(fig_sim, use_container_width=True)

    st.subheader("L2 Distance Table")
    n = len(all_labels)
    dist_matrix = np.array([[np.linalg.norm(all_matrix[i] - all_matrix[j])
                              for j in range(n)] for i in range(n)])
    fig_dist = px.imshow(
        dist_matrix, x=all_labels, y=all_labels,
        color_continuous_scale="OrRd",
        title="L2 Distance (0 = identical)", text_auto=".2f",
    )
    st.plotly_chart(fig_dist, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 8 — PCA
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "9 · PCA":
    st.title("PCA — Weight Space")

    client_map, matrix, client_ids = latest_client_weights()
    if len(client_ids) < 2:
        st.info("Need at least 2 nodes for PCA.")
        st.stop()

    all_labels = client_ids + (["Global"] if global_w is not None else [])
    all_matrix = np.vstack([matrix, global_w]) if global_w is not None else matrix

    projected = compute_pca(all_matrix)
    df = pd.DataFrame({
        "PC1":   projected[:, 0],
        "PC2":   projected[:, 1],
        "Node":  all_labels,
        "Color": color_list(all_labels),
        "Size":  [18 if l == "Global" else 12 for l in all_labels],
    })

    fig = go.Figure()
    for _, row in df.iterrows():
        fig.add_trace(go.Scatter(
            x=[row["PC1"]], y=[row["PC2"]],
            mode="markers+text", text=[row["Node"]],
            textposition="top center",
            marker=dict(color=row["Color"], size=row["Size"],
                        symbol="diamond" if row["Node"] == "Global" else "circle",
                        line=dict(color="white", width=1.5)),
            name=row["Node"], showlegend=True,
        ))
    fig.update_layout(title="332 Weights → 2D PCA  (each point = one node's full weight vector)",
                      xaxis_title="PC1", yaxis_title="PC2",
                      plot_bgcolor="#F8F9FA", legend_title="Node")
    st.plotly_chart(fig, use_container_width=True)

    # global model trajectory
    round_nums = sorted(set(r["round_number"] for r in rounds))
    if len(round_nums) >= 2:
        st.subheader("Global Model Trajectory Over Rounds")
        global_vecs, valid_rounds = [], []
        for rn in round_nums:
            gw = get_global_model(rn)
            if gw is not None:
                global_vecs.append(gw)
                valid_rounds.append(rn)
        if len(global_vecs) >= 2:
            traj = compute_pca(np.array(global_vecs))
            df_t = pd.DataFrame({"PC1": traj[:, 0], "PC2": traj[:, 1], "Round": valid_rounds})
            fig_t = px.line(df_t, x="PC1", y="PC2", text="Round", markers=True,
                            title="How the global model moves in weight space each round",
                            color_discrete_sequence=[GLOBAL_COLOR])
            fig_t.update_traces(marker_size=10, line_width=2)
            st.plotly_chart(fig_t, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 9 — Activity Distribution
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "10 · Activity Distribution":
    st.title("Activity Distribution")

    updates_with_counts = [u for u in updates if u.get("class_counts")]
    if not updates_with_counts:
        st.info("No class_counts data yet. Send updates with 'class_counts' field.")
        st.stop()

    client_counts: dict = {}
    for u in updates_with_counts:
        cid = u["client_id"]
        if cid not in client_counts:
            client_counts[cid] = {c: 0 for c in CLASS_NAMES}
        for cls, cnt in u["class_counts"].items():
            if cls in client_counts[cid]:
                client_counts[cid][cls] += int(cnt)

    rows = [{"Node": cid, "Class": cls, "Count": cnt}
            for cid, counts in client_counts.items()
            for cls, cnt in counts.items()]
    df = pd.DataFrame(rows)

    col1, col2 = st.columns(2)
    with col1:
        fig1 = px.bar(df, x="Class", y="Count", color="Node",
                      color_discrete_map=COLOR_MAP,
                      barmode="group", title="Class Counts per Node")
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        fig2 = px.bar(df, x="Node", y="Count", color="Class",
                      barmode="stack", title="Stacked Activity per Node")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Class Balance per Node (IID check)")
    cols_pie = st.columns(min(len(client_counts), 4))
    for i, (cid, counts) in enumerate(client_counts.items()):
        total = sum(counts.values())
        if total == 0:
            continue
        nc = COLOR_MAP.get(cid, "#999")
        fig3 = go.Figure(go.Pie(
            labels=list(counts.keys()),
            values=list(counts.values()),
            hole=0.35,
            title=dict(text=f"<b>{cid}</b><br>n={total}", font=dict(color=nc)),
            marker_colors=px.colors.qualitative.Set2,
        ))
        cols_pie[i % len(cols_pie)].plotly_chart(fig3, use_container_width=True)
