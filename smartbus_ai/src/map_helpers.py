"""
SmartTransit AI — Interactive Map & Route Visualization Helpers
Provides geographic coordinates, corridor polylines, and map rendering for
bus routes with color-coded crowding levels (Low: Green, Medium: Amber, High: Red).
"""

import os
import pandas as pd
import numpy as np
import pydeck as pdk

# Configured threshold constants
CROWD_LOW_THRESHOLD = 40
CROWD_HIGH_THRESHOLD = 70

# Color definitions matching modern transit design
CROWD_RGB = {
    "Low": [16, 185, 129],      # Emerald Green (#10B981)
    "Medium": [245, 158, 11],   # Amber / Warm Yellow (#F59E0B)
    "High": [239, 68, 68],      # Coral Red (#EF4444)
}

CROWD_HEX = {
    "Low": "#10B981",
    "Medium": "#F59E0B",
    "High": "#EF4444",
}

# Accurate Coimbatore geographic coordinates for all 33 corridor stop instances
STOP_COORDINATES = {
    # Terminals and major interchanges
    "Gandhipuram Bus Stand": (11.0185, 76.9655),
    "Coimbatore Railway Station": (10.9989, 76.9637),
    "Ukkadam Bus Stand": (10.9890, 76.9550),

    # LD-1: Gandhipuram - Karamadai (North along Mettupalayam Rd)
    "Mettupalayam Road Junction [sim]": (11.0345, 76.9530),
    "Perur Chettipalayam [sim]": (11.0550, 76.9490),
    "Annur Road Junction [sim]": (11.0680, 76.9460),
    "Thudiyalur [sim]": (11.0779, 76.9442),
    "Karamadai Town [sim]": (11.2380, 76.9550),
    "Karamadai Bus Stand": (11.2440, 76.9600),

    # LD-2: Gandhipuram - Thondamuthur (West)
    "Saibaba Colony [sim]": (11.0267, 76.9405),
    "Vadavalli Junction [sim]": (11.0210, 76.9015),
    "Madukkarai Road [sim]": (11.0080, 76.8700),
    "Thondamuthur Town [sim]": (10.9950, 76.8370),
    "Thondamuthur Bus Stand": (10.9980, 76.8320),

    # LD-3: Gandhipuram - Valayar (South-West)
    "Podanur Junction [sim]": (10.9632, 76.9740),
    "Coimbatore South [sim]": (10.9400, 76.9650),
    "Madukkarai [sim]": (10.9020, 76.9600),
    "Ettimadai [sim]": (10.8980, 76.8970),
    "Walayar [sim]": (10.8350, 76.8520),
    "Valayar Check Post": (10.8310, 76.8480),

    # LD-4: Ukkadam - Somanur (East)
    "Singanallur [sim]": (10.9995, 77.0255),
    "Vellalore [sim]": (10.9670, 77.0180),
    "Karumathampatty [sim]": (11.1070, 77.1780),
    "Somanur Bus Stop": (11.0910, 77.1990),

    # LD-5: RailwayStation - Kinathukadavu (South)
    "Kinathukadavu Town [sim]": (10.8250, 77.0180),
    "Kinathukadavu Bus Stand": (10.8200, 77.0220),

    # Template Dataset Stops
    "Central Metro Terminal": (11.0185, 76.9655),
    "Commercial Boulevard": (11.0380, 76.9850),
    "Transit Junction North": (11.0620, 77.0100),
    "Aviation Plaza": (11.0950, 77.0350),
    "International Airport Hub": (11.1300, 77.0580),
    "University Avenue": (11.0250, 76.9320),
    "Financial District": (11.0120, 76.8950),
    "Cyber City Square": (10.9980, 76.8620),
    "Innovation Tech Park": (10.9850, 76.8300),
    "South Gateway Station": (10.9900, 76.9600),
    "Riverside Promenade": (10.9650, 76.9720),
    "Harbour Crossing": (10.9400, 76.9950),
    "Old Town Market": (10.9150, 77.0250),
    "Maritime Terminal": (10.8900, 77.0500),
}

def get_stop_coords(stop_name: str, fallback_lat=11.0185, fallback_lon=76.9655):
    """Retrieve latitude and longitude for a stop name."""
    if stop_name in STOP_COORDINATES:
        return STOP_COORDINATES[stop_name]
    clean = stop_name.replace(" [sim]", "").replace("[sim]", "").strip()
    for k, v in STOP_COORDINATES.items():
        if clean.lower() in k.lower():
            return v
    return (fallback_lat, fallback_lon)

def build_corridor_predictions(df_v3: pd.DataFrame, corridor_id: str, hour: int, dow: int, is_we: int,
                               m_board, m_alight, m_occ, m_dem) -> pd.DataFrame:
    """Computes stop-by-stop ML predictions for a corridor."""
    corr_stops = (df_v3[df_v3["corridor_id"] == corridor_id]
                  [["stop_id", "stop_name", "stop_sequence", "route_name"]]
                  .drop_duplicates()
                  .sort_values("stop_sequence"))

    def tod(h):
        if 5 <= h <= 11: return "Morning"
        if 12 <= h <= 16: return "Afternoon"
        if 17 <= h <= 20: return "Evening"
        return "Night"

    rows = []
    for _, s in corr_stops.iterrows():
        seq = int(s["stop_sequence"])
        sid = str(s["stop_id"])
        sname = str(s["stop_name"])
        clean_name = sname.replace(" [sim]", "").replace("[sim]", "").strip()

        feat_row = pd.DataFrame([{
            "stop_sequence": seq,
            "hour": int(hour),
            "day_of_week": int(dow),
            "is_weekend": int(is_we),
            "corridor_id": str(corridor_id),
            "stop_id": sid,
            "time_of_day": tod(hour),
        }])

        # Predictions
        pred_b = 5.0
        if m_board is not None:
            try: pred_b = max(0.0, float(m_board.predict(feat_row)[0]))
            except Exception: pass

        pred_a = 4.0
        if m_alight is not None:
            try: pred_a = max(0.0, float(m_alight.predict(feat_row)[0]))
            except Exception: pass

        pred_occ = 35.0
        if m_occ is not None:
            try: pred_occ = max(0.0, min(100.0, float(m_occ.predict(feat_row)[0])))
            except Exception: pass

        pred_dem = "Low"
        if m_dem is not None:
            try: pred_dem = str(m_dem.predict(feat_row)[0])
            except Exception:
                pred_dem = "High" if pred_occ >= CROWD_HIGH_THRESHOLD else ("Medium" if pred_occ >= CROWD_LOW_THRESHOLD else "Low")
        else:
            pred_dem = "High" if pred_occ >= CROWD_HIGH_THRESHOLD else ("Medium" if pred_occ >= CROWD_LOW_THRESHOLD else "Low")

        lat, lon = get_stop_coords(sname)
        rgb = CROWD_RGB.get(pred_dem, [16, 185, 129])
        hex_color = CROWD_HEX.get(pred_dem, "#10B981")

        rows.append({
            "corridor_id": corridor_id,
            "route_name": s["route_name"],
            "stop_sequence": seq,
            "stop_id": sid,
            "stop_name": sname,
            "clean_stop_name": clean_name,
            "latitude": lat,
            "longitude": lon,
            "boardings": round(pred_b, 1),
            "alightings": round(pred_a, 1),
            "occupancy_pct": round(pred_occ, 1),
            "crowd_level": pred_dem,
            "color_rgb": rgb,
            "color_hex": hex_color,
            "marker_size": 22 + int(pred_occ * 0.4),
        })

    return pd.DataFrame(rows)


def create_corridor_deck(pred_df: pd.DataFrame, view_lat=None, view_lon=None, zoom=11):
    """Creates a light-themed PyDeck Deck for full interactive crowd map."""
    if pred_df.empty:
        return None

    if view_lat is None: view_lat = float(pred_df["latitude"].mean())
    if view_lon is None: view_lon = float(pred_df["longitude"].mean())

    sorted_df = pred_df.sort_values("stop_sequence")
    path_coords = [[float(r["longitude"]), float(r["latitude"])] for _, r in sorted_df.iterrows()]
    path_data = [{"path": path_coords, "name": str(sorted_df["route_name"].iloc[0])}]

    path_layer = pdk.Layer(
        "PathLayer",
        data=path_data,
        get_path="path",
        get_color=[2, 132, 199, 230],  # Transit Blue
        width_min_pixels=5,
        width_max_pixels=8,
        pickable=False,
    )

    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=pred_df,
        get_position=["longitude", "latitude"],
        get_color="color_rgb",
        get_radius=550,
        radius_min_pixels=8,
        radius_max_pixels=22,
        pickable=True,
        auto_highlight=True,
    )

    text_layer = pdk.Layer(
        "TextLayer",
        data=pred_df,
        get_position=["longitude", "latitude"],
        get_text="clean_stop_name",
        get_size=12,
        get_color=[15, 23, 42, 230],
        get_alignment_baseline="'bottom'",
        get_pixel_offset=[0, -14],
    )

    view_state = pdk.ViewState(
        latitude=view_lat,
        longitude=view_lon,
        zoom=zoom,
        pitch=0,
        bearing=0,
    )

    tooltip = {
        "html": """
        <div style="background:#0F172A;color:#FFFFFF;padding:12px 16px;border-radius:10px;font-family:sans-serif;font-size:12px;box-shadow:0 8px 24px rgba(0,0,0,0.3);">
            <div style="font-weight:800;font-size:14px;color:#38BDF8;margin-bottom:4px;">Stop {stop_sequence}: {clean_stop_name}</div>
            <div style="margin-bottom:3px;color:#94A3B8;">Corridor: <b style="color:#FFF;">{corridor_id}</b> ({route_name})</div>
            <div style="margin-bottom:3px;">Crowd Level: <b style="color:{color_hex};">{crowd_level}</b></div>
            <div style="margin-bottom:3px;">Estimated Occupancy: <b style="color:#FFF;">{occupancy_pct}%</b></div>
            <div>Boarding: <b>{boardings}</b> | Alighting: <b>{alightings}</b> pax</div>
        </div>
        """,
        "style": {"backgroundColor": "transparent", "border": "none"}
    }

    return pdk.Deck(
        layers=[path_layer, scatter_layer, text_layer],
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style=pdk.map_styles.CARTO_LIGHT,
    )


def create_network_overview_deck(pred_df: pd.DataFrame):
    """
    Creates a compact, light-themed network overview map deck showing multiple
    transit corridors and color-coded stops across Coimbatore.
    """
    if pred_df.empty:
        return None

    view_lat = float(pred_df["latitude"].mean())
    view_lon = float(pred_df["longitude"].mean())

    # Build individual paths per corridor with distinct line colors
    corr_colors = {
        "LD-1": [2, 132, 199, 230],   # Transit Blue
        "LD-2": [13, 148, 136, 230],  # Teal
        "LD-3": [245, 158, 11, 230],  # Amber
        "LD-4": [139, 92, 246, 230],  # Purple
        "LD-5": [16, 185, 129, 230],  # Emerald
        "TC-1": [2, 132, 199, 230],   # Transit Blue
        "TC-2": [13, 148, 136, 230],  # Teal
        "TC-3": [245, 158, 11, 230],  # Amber
    }

    path_data = []
    if "corridor_id" in pred_df.columns:
        for cid, group in pred_df.groupby("corridor_id"):
            grp_sorted = group.sort_values("stop_sequence")
            coords = [[float(r["longitude"]), float(r["latitude"])] for _, r in grp_sorted.iterrows()]
            if len(coords) >= 2:
                path_data.append({
                    "path": coords,
                    "corridor_id": cid,
                    "color": corr_colors.get(cid, [2, 132, 199, 230]),
                })
    else:
        sorted_df = pred_df.sort_values("stop_sequence")
        path_coords = [[float(r["longitude"]), float(r["latitude"])] for _, r in sorted_df.iterrows()]
        path_data = [{"path": path_coords, "color": [2, 132, 199, 230]}]

    path_layer = pdk.Layer(
        "PathLayer",
        data=path_data,
        get_path="path",
        get_color="color",
        width_min_pixels=4,
        width_max_pixels=6,
        pickable=False,
    )

    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=pred_df,
        get_position=["longitude", "latitude"],
        get_color="color_rgb",
        get_radius=550,
        radius_min_pixels=6,
        radius_max_pixels=16,
        pickable=True,
        auto_highlight=True,
    )

    view_state = pdk.ViewState(
        latitude=view_lat,
        longitude=view_lon,
        zoom=10.2,
        pitch=0,
        bearing=0,
    )

    tooltip = {
        "html": "<div style='background:#0F172A;color:#FFF;padding:8px 12px;border-radius:6px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,0.25);'><b>{clean_stop_name}</b><br>Corridor: <b>{corridor_id}</b><br>Crowd: <span style='color:{color_hex};font-weight:700;'>{crowd_level}</span> ({occupancy_pct}%)</div>",
        "style": {"backgroundColor": "transparent", "border": "none"}
    }

    return pdk.Deck(
        layers=[path_layer, scatter_layer],
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style=pdk.map_styles.CARTO_LIGHT,
    )
