"""
Dataset preview panel utilities.
Renders: 2D scatter plot of features + class distribution bar chart.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
# consistent color palette for classes
CLASS_COLORS = px.colors.qualitative.Set2

def plot_dataset(X:np.ndarray, y:np.ndarray, feature_names:list[str], class_names:list[str], title:str="Dataset Preview", mode:str="2D") -> go.Figure:
    """
    Build a side-by-side Plotly figure:
      Left:  2D or 3D scatter plot
      Right: Class distribution bar chart
    """
    n_classes = len(np.unique(y))
    if feature_names is None or len(feature_names) < 2:
        feature_names = [f"Feature {i}" for i in range(X.shape[1])]
    if class_names is None:
        class_names = [f"Class {i}" for i in range(n_classes)]
    
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Feature Space", "Class Distribution"],
        column_widths=[0.65, 0.35],
        horizontal_spacing=0.08
    )

    # ------Left: Scatter (2D or 3D)------
    for class_idx in np.unique(y):
        mask = y == class_idx
        color = CLASS_COLORS[class_idx % len(CLASS_COLORS)]
        label = class_names[class_idx] if class_idx < len(class_names) else f"Class {class_idx}"

        if mode == "3D" and X.shape[1] >= 3:
            fig.add_trace(
                go.Scatter3d(
                    x=X[mask, 0], y=X[mask, 1], z=X[mask, 2],
                    mode="markers", name=label,
                    marker=dict(color=color, size=4, opacity=0.8, line=dict(width=0.5, color="#0d0f14")),
                    hovertemplate=f"<b>{label}</b><br>{feature_names[0]}: %{{x:.2f}}<br>{feature_names[1]}: %{{y:.2f}}<br>{feature_names[2]}: %{{z:.2f}}<extra></extra>"
                ), row=1, col=1
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=X[mask, 0], y=X[mask, 1],
                    mode="markers", name=label,
                    marker=dict(color=color, size=7, opacity=0.8, line=dict(width=0.5, color="#0d0f14")),
                    hovertemplate=f"<b>{label}</b><br>{feature_names[0]}: %{{x:.3f}}<br>{feature_names[1]}: %{{y:.3f}}<extra></extra>"
                ), row=1, col=1
            )

    fig.update_xaxes(title_text=feature_names[0], row=1, col=1, showgrid=True, gridwidth=1)
    fig.update_yaxes(title_text=feature_names[1], row=1, col=1, showgrid=True, gridwidth=1)

        # ------Right: Bar chart------
    unique_classes, counts = np.unique(y, return_counts=True)
    bar_labels = [class_names[c] if c < len(class_names) else f"Class {c}" for c in unique_classes]
    bar_colors = [CLASS_COLORS[c % len(CLASS_COLORS)] for c in unique_classes]

    fig.add_trace(
        go.Bar(
            x=bar_labels,
            y=counts,
            marker_color = bar_colors,
            showlegend=False,
            text=counts,
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Count: %{y}<extra></extra>",
        ),
        row=1,
        col=2
    )

    fig.update_xaxes(title_text="Class", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=2, showgrid=True, gridwidth=1)

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=16)),
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02, bgcolor="rgba(0,0,0,0)"),
        height=480 if mode == "3D" else 420,
        margin=dict(l=20, r=20, t=70, b=40),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13, 15, 20, 1)",
    )

    if mode == "3D":
        fig.update_layout(scene=dict(
            xaxis_title=feature_names[0],
            yaxis_title=feature_names[1],
            zaxis_title=feature_names[2] if len(feature_names) > 2 else "Z",
            bgcolor="rgba(13, 15, 20, 1)"
        ))
 
    return fig

def plot_correlation_matrix(df: "pd.DataFrame") -> go.Figure:
    """Generates a heatmap of feature correlations."""
    corr = df.corr()
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale="RdBu",
        zmin=-1, zmax=1,
        hovertemplate="Feature A: %{y}<br>Feature B: %{x}<br>Correlation: %{z:.3f}<extra></extra>"
    ))
    fig.update_layout(
        title="Feature Correlation Matrix",
        height=400,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig