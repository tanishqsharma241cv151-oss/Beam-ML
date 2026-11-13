
import numpy as np
import plotly.graph_objects as go


def create_beam_schematic(row):
    n = int(row["n_spans"])
    lengths = np.array([
        float(row[f"L{i+1}"]) for i in range(n)
    ])

    nodes = np.concatenate(([0.0], np.cumsum(lengths)))
    total_length = nodes[-1]

    fig = go.Figure()

    # Beam
    fig.add_trace(go.Scatter(
        x=[0, total_length],
        y=[0, 0],
        mode="lines",
        line=dict(color="#3B82F6", width=8),
        name="Beam",
        hoverinfo="skip"
    ))

    # Supports: 0 = pinned/roller, 1 = fixed, 2 = free
    left = int(row["left_support"])
    right = int(row["right_support"])

    for j, x in enumerate(nodes):
        if j == 0:
            support = left
        elif j == n:
            support = right
        else:
            support = 0

        if support == 2:
            continue

        if support == 1:
            fig.add_shape(
                type="rect",
                x0=x-total_length*0.008,
                x1=x+total_length*0.008,
                y0=-0.20,
                y1=0.20,
                fillcolor="#64748B",
                line_color="#64748B"
            )
        else:
            fig.add_trace(go.Scatter(
                x=[x],
                y=[-0.14],
                mode="markers",
                marker=dict(
                    symbol="triangle-up",
                    size=18,
                    color="#94A3B8"
                ),
                showlegend=False,
                hovertemplate=f"Support {j+1}<extra></extra>"
            ))

    # Loads
    for i in range(n):
        x0 = nodes[i]
        L = lengths[i]

        w = float(row[f"w{i+1}"])
        P = float(row[f"P{i+1}"])
        a = float(row[f"aP{i+1}"])

        if abs(w) > 1e-10:
            for x in np.linspace(x0+0.07*L, x0+0.93*L, 7):
                fig.add_annotation(
                    x=x, y=0.03,
                    ax=x, ay=0.58,
                    xref="x", yref="y",
                    axref="x", ayref="y",
                    showarrow=True,
                    arrowhead=2,
                    arrowcolor="#F59E0B",
                    arrowwidth=1.5
                )

            fig.add_annotation(
                x=x0+L/2,
                y=0.72,
                text=f"w{i+1} = {w:g} kN/m",
                showarrow=False,
                font=dict(size=11)
            )

        if abs(P) > 1e-10:
            xp = x0+a*L

            fig.add_annotation(
                x=xp, y=0.03,
                ax=xp, ay=1.08,
                xref="x", yref="y",
                axref="x", ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowcolor="#EF4444",
                arrowwidth=2.5
            )

            fig.add_annotation(
                x=xp,
                y=1.22,
                text=f"P{i+1} = {P:g} kN",
                showarrow=False,
                font=dict(size=11)
            )

        fig.add_annotation(
            x=x0+L/2,
            y=-0.48,
            text=f"L{i+1} = {L:g} m",
            showarrow=False,
            font=dict(size=12)
        )

    fig.update_layout(
        title="Beam Configuration",
        height=340,
        margin=dict(l=25, r=25, t=55, b=25),
        xaxis=dict(
            title="Position along beam (m)",
            range=[
                -0.05*total_length,
                1.05*total_length
            ],
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            visible=False,
            range=[-0.75, 1.55],
            fixedrange=True
        ),
        showlegend=False,
        template="plotly_white"
    )

    return fig
