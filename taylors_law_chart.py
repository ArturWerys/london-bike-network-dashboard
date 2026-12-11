from io import BytesIO
import os
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from config import format_hour_ranges

import numpy as np
import streamlit as st
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from config import MONTH_OPTIONS, TIME_WINDOWS


# Matplotlib nie zawsze wykrywa czcionki zainstalowane dla użytkownika Windows.
if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
    user_fonts = Path(os.environ["LOCALAPPDATA"]) / "Microsoft/Windows/Fonts"
    for font_path in user_fonts.glob("SourceSansPro-*.ttf"):
        font_manager.fontManager.addfont(str(font_path))

EXPORT_DPI = 300
POINT_COLORS = ["#80C4E9", "#B19CD9", "#8FD6AC", "#D98BA7", "#E7B77F"]
LINE_COLORS = ["#102A43", "#65458C", "#326B50", "#963D60", "#A65E19"]
DAY_TYPE_COLORS = {
    "Dni robocze": ("#66C2C2", "#00796B"),
    "Weekendy": ("#B39DDB", "#4A2176"),
}
MARKERS = ["o", "^", "s", "D", "P"]
POINT_ALPHA = 0.7
SERIES_STYLE_INDEX = {
    "Wszystkie dni": 0,
    "Dni robocze": 0,
    "Weekendy": 1,
    "Dni deszczowe": 0,
    "Dni bezdeszczowe": 1,
    **{label: index for index, (label, _) in enumerate(TIME_WINDOWS[1:])},
}
plt.rcParams.update({
    "font.family": "Source Sans Pro",
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 20,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 20,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Source Sans Pro",
    "mathtext.it": "Source Sans Pro:italic",
    "mathtext.bf": "Source Sans Pro:bold",
    "savefig.dpi": EXPORT_DPI,
})


def add_weather_day_count(ax, rain_option, day_count, group_label=None):
    """Dodaj do legendy liczbę analizowanych dni z wektorową ikoną pogody."""
    weather_styles = {
        "Dni deszczowe": ("\u2602", "#3498DB", "dzień deszczowy", "dni deszczowych"),
        "Dni bezdeszczowe": ("\u2600", "#F5A623", "dzień bezdeszczowy", "dni bezdeszczowych"),
    }
    if day_count is None or rain_option not in weather_styles:
        return
    symbol, color, singular, plural = weather_styles[rain_option]
    label = f"{day_count} {singular if day_count == 1 else plural}"
    if group_label and group_label != rain_option:
        label = f"{group_label} - {label}"
    # DejaVu Sans jest dostarczana z Matplotlib i zawiera obie ikony.
    icon = TextPath((0, 0), symbol, size=1,
                    prop=font_manager.FontProperties(family="DejaVu Sans"))
    bounds = icon.get_extents()
    icon = icon.transformed(Affine2D().translate(
        -bounds.x0 - bounds.width / 2, -bounds.y0 - bounds.height / 2
    ))
    ax.plot([], [], linestyle="None", marker=icon, markersize=13,
            color=color, markeredgewidth=0, label=label, gid="weather-day-count")


def show_taylor_chart(
    mean_values,
    variance_values,
    selected_years,
    selected_month,
    selected_day_type,
    selected_hour_ranges,
    selected_rain_option,
    mean_log = None,
    variance_log = None,
    excluded_high_mean_points=0,
    excluded_low_mean_points=0,
    binned=True,
    ax=None,
    clouds_only=False,
    stats_position=(0.98, 0.02),
    series_label=None,
    stats_fontsize=None,
    analyzed_day_count=None,
):
    """Wyświetl chmurę stacji z opcjonalnym dopasowaniem prawa Taylora."""

    years_label = ", ".join(str(year) for year in selected_years)
    if selected_month == MONTH_OPTIONS[0]:
        year_prefix = "rok" if len(selected_years) == 1 else "lata"
        period_label = f"{year_prefix} {years_label}"
    else:
        period_label = f"{selected_month.lower()} {years_label}"

    if selected_day_type != "Wszystkie dni":
        period_label += f", {selected_day_type.lower()}"

    if selected_hour_ranges is not None:
        period_label += f", {format_hour_ranges(selected_hour_ranges)}"
    
    if selected_rain_option != "Wszystkie dni":
        period_label += f", {selected_rain_option.lower()}"

    chart_title = f"Analiza prawa Taylora, {period_label}"
    standalone = ax is None
    if standalone:
        st.subheader(chart_title)

    if not clouds_only:
        if binned:
            mean_log = np.asarray(mean_log)
            variance_log = np.asarray(variance_log)
        else:
            mean_log = np.asarray(mean_values)
            variance_log = np.asarray(variance_values)

        order = np.argsort(mean_log)
        mean_log = mean_log[order]
        variance_log = variance_log[order]

        # Punkty uwzględnione w dopasowaniu
        n = len(mean_log)
        fit_mask = np.zeros(n, dtype=bool)
        fit_mask[excluded_low_mean_points:max(0, n - excluded_high_mean_points)] = True

        if fit_mask.sum() < 2:
            st.warning("Za mało punktów do dopasowania. Obniż progi lub zmniejsz liczbę pomijanych punktów.")
            return

        excluded_mask = ~fit_mask

        # Dopasowanie prawa Taylora
        x = np.log(mean_log[fit_mask])
        y = np.log(variance_log[fit_mask])

        alpha, log_A = np.polyfit(x, y, 1)
        A = np.exp(log_A)

        # Ocena jakości dopasowania
        y_pred = alpha * x + log_A
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        alpha_str = f"{alpha:.3f}".replace(".", ",")
        r_squared_str = f"{r_squared:.3f}".replace(".", ",")

        # Generowanie dopasowanej funkcji
        x_fit = np.geomspace(
            mean_log[fit_mask].min(),
            mean_log[fit_mask].max(),
            100
        )
        y_fit = A * x_fit**alpha

    # Wykres
    series_label = series_label or selected_day_type
    style_index = SERIES_STYLE_INDEX[series_label]
    cloud_color, fit_color = DAY_TYPE_COLORS.get(
        series_label, (POINT_COLORS[style_index], LINE_COLORS[style_index])
    )
    series_prefix = "" if standalone else f"{series_label} - "

    if standalone:
        fig, ax = plt.subplots(figsize=(10, 7))

    # Chmura punktów – poszczególne stacje
    ax.scatter(
        mean_values,
        variance_values,
        color=cloud_color,
        alpha=POINT_ALPHA,
        marker=MARKERS[style_index] if not standalone else "o",
        s=36,
        zorder=1,
        label="Poszczególne stacje" if standalone else f"Poszczególne stacje: {series_label.lower()}"
    )

    if binned and not clouds_only:

        # Punkty po binowaniu uwzględnione w dopasowaniu
        ax.scatter(
            mean_log[fit_mask],
            variance_log[fit_mask],
            color=fit_color,
            alpha=0.7,
            marker="D",
            s=70,
            zorder=3,
            label="Punkty po binowaniu logarytmicznym" if standalone else f"{series_prefix}po binowaniu"
        )

        # Punkty pominięte w dopasowaniu
        if excluded_mask.any():
            ax.scatter(
                mean_log[excluded_mask],
                variance_log[excluded_mask],
                marker="D",
                facecolors="white",
                edgecolors=fit_color,
                linewidths=1.8,
                s=85,
                zorder=3,
                label="Punkty pominięte w dopasowaniu" if standalone else f"{series_prefix}pominięte w dopasowaniu"
            )

    if not clouds_only:
        # Dopasowana funkcja potęgowa
        ax.plot(
            x_fit,
            y_fit,
            color=fit_color,
            linewidth=2.5,
            zorder=2,
            label="Dopasowana funkcja" if standalone else f"{series_prefix}dopasowanie"
        )

    # Skale i opisy
    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Średnia dzienna liczba wypożyczeń")
    ax.set_ylabel("Wariancja")

    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10))
        axis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:g}")
        )
        axis.set_minor_locator(NullLocator())

    ax.grid(True, which="major", axis="both", alpha=0.3)
    add_weather_day_count(
        ax, selected_rain_option, analyzed_day_count,
        group_label=None if standalone else series_label,
    )
    ax.legend(
        loc="upper left", frameon=False,
        fontsize=12 if not standalone and not clouds_only else 14,
    )
    if not clouds_only:
        stats_text = fr"$\alpha = {alpha_str}$" + "\n" + fr"$R^2 = {r_squared_str}$"
        if not standalone:
            stats_text = f"{series_label}\n{stats_text}"
        ax.text(
            *stats_position,
            stats_text,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=stats_fontsize or (18 if standalone else 16),
            color="black",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=3),
            zorder=5,
        )

    if not standalone:
        return True

    fig.suptitle(
        chart_title,
        fontsize=20
    )

    fig.tight_layout()

    try:
        # Jeden render PNG dla podglądu i pobierania zachowuje identyczny styl.
        with BytesIO() as image_buffer:
            fig.savefig(
                image_buffer,
                format="png",
                dpi=EXPORT_DPI,
                bbox_inches="tight"
            )
            image_data = image_buffer.getvalue()
            st.image(image_data, width=1000)

            month_number = MONTH_OPTIONS.index(selected_month)
            file_years = "_".join(str(year) for year in selected_years)
            file_period = (
                f"{file_years}_{month_number:02d}"
                if month_number else file_years
            )
            weather_suffix = {
                "Wszystkie dni": "",
                "Dni deszczowe": "_deszczowe",
                "Dni bezdeszczowe": "_bezdeszczowe",
            }[selected_rain_option]
            mode_suffix = "_chmura" if clouds_only else ""
            st.download_button(
                f"Zapisz wykres jako PNG ({EXPORT_DPI} DPI)",
                data=image_data,
                file_name=f"prawo_taylora_{file_period}{weather_suffix}{mode_suffix}.png",
                mime="image/png",
                on_click="ignore",
            )
    finally:
        plt.close(fig)


def show_taylor_comparison(
    panels, *, clouds_only=False, comparison_kind="day_type",
    selected_day_type="Wszystkie dni", **options,
):
    """Nałóż chmury i opcjonalne niezależne dopasowania na wspólne osie."""
    years = ", ".join(map(str, options["selected_years"]))
    period = (f"rok {years}" if len(options["selected_years"]) == 1 else f"lata {years}")
    if options["selected_month"] != MONTH_OPTIONS[0]:
        period = f"{options['selected_month'].lower()} {years}"
    title = f"Analiza prawa Taylora, {period}"
    if comparison_kind != "hours" and options["selected_hour_ranges"] is not None:
        title += f", {format_hour_ranges(options['selected_hour_ranges'])}"
    if comparison_kind == "weather":
        if selected_day_type != "Wszystkie dni":
            title += f", {selected_day_type.lower()}"
        title += ", dni deszczowe i bezdeszczowe"
        file_groups = "deszczowe_bezdeszczowe"
        file_groups += {"Wszystkie dni": "", "Dni robocze": "_robocze", "Weekendy": "_weekendy"}[selected_day_type]
    elif comparison_kind == "day_type":
        if options["selected_rain_option"] != "Wszystkie dni":
            title += f", {options['selected_rain_option'].lower()}"
        title += ", dni robocze i weekendy"
        file_groups = "robocze_weekendy"
        file_groups += {"Wszystkie dni": "", "Dni deszczowe": "_deszczowe", "Dni bezdeszczowe": "_bezdeszczowe"}[options["selected_rain_option"]]
    elif comparison_kind == "hours":
        if selected_day_type != "Wszystkie dni":
            title += f", {selected_day_type.lower()}"
        if options["selected_rain_option"] != "Wszystkie dni":
            title += f", {options['selected_rain_option'].lower()}"
        title += ", przedziały godzinowe"
        file_groups = "godziny_" + "_".join(label.replace(":", "") for label, _ in panels)
        file_groups += {"Wszystkie dni": "", "Dni robocze": "_robocze", "Weekendy": "_weekendy"}[selected_day_type]
        file_groups += {"Wszystkie dni": "", "Dni deszczowe": "_deszczowe", "Dni bezdeszczowe": "_bezdeszczowe"}[options["selected_rain_option"]]
    else:
        raise ValueError(f"Nieznany rodzaj porównania: {comparison_kind}")
    many_series = len(panels) > 2
    fig, ax = plt.subplots(figsize=(12, 8) if many_series else (10, 7))
    try:
        for index, (group_label, data) in enumerate(panels):
            group_options = dict(options)
            if comparison_kind == "weather":
                group_options["selected_day_type"] = selected_day_type
                group_options["selected_rain_option"] = group_label
            elif comparison_kind == "hours":
                group_options["selected_day_type"] = selected_day_type
                group_options["selected_hour_ranges"] = [dict(TIME_WINDOWS)[group_label]]
            else:
                group_options["selected_day_type"] = group_label
            stats_position = (
                (0.76 + 0.22 * (index % 2),
                 0.02 + 0.18 * ((len(panels) + 1) // 2 - 1 - index // 2))
                if many_series else
                (0.98, 0.02 + 0.19 * (len(panels) - 1 - index))
            )
            if not show_taylor_chart(
                **data, **group_options, series_label=group_label, ax=ax,
                clouds_only=clouds_only,
                stats_position=stats_position,
                stats_fontsize=14 if many_series else 16,
            ):
                st.warning(f"Nie można utworzyć porównania: {group_label.lower()}.")
                return
        if many_series:
            # Jedna pozycja na serię zachowuje czytelność przy wielu chmurach.
            handles = []
            for group_label, _ in panels:
                style_index = SERIES_STYLE_INDEX[group_label]
                cloud_color, fit_color = DAY_TYPE_COLORS.get(
                    group_label, (POINT_COLORS[style_index], LINE_COLORS[style_index])
                )
                point_color = to_rgba(cloud_color, POINT_ALPHA)
                handles.append(Line2D(
                    [], [], label=group_label, marker=MARKERS[style_index],
                    color=fit_color, linewidth=2.5,
                    linestyle="None" if clouds_only else "-",
                    markerfacecolor=point_color, markeredgecolor=point_color,
                    markersize=6,
                ))
            if not clouds_only and options.get("binned", True):
                handles.append(Line2D(
                    [], [], label="Punkty po binowaniu", marker="D",
                    color="0.35", linestyle="None", markersize=7,
                ))
                if any("pominięte" in collection.get_label() for collection in ax.collections):
                    handles.append(Line2D(
                        [], [], label="Punkty pominięte w dopasowaniu", marker="D",
                        markerfacecolor="white", markeredgecolor="0.35",
                        linestyle="None", markersize=7,
                    ))
            handles.extend(line for line in ax.lines if line.get_gid() == "weather-day-count")
            ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=14)
        fig.suptitle(fill(title, width=75), fontsize=20)
        fig.tight_layout()
        st.subheader(title)
        with BytesIO() as buffer:
            fig.savefig(buffer, format="png", dpi=EXPORT_DPI, bbox_inches="tight")
            image_data = buffer.getvalue()
        st.image(image_data, width=1000)
        file_years = "_".join(map(str, options["selected_years"]))
        month = MONTH_OPTIONS.index(options["selected_month"])
        mode_suffix = "_chmury" if clouds_only else (
            "_z_binowaniem" if options.get("binned", True) else "_bez_binowania"
        )
        st.download_button(
            f"Zapisz porównanie jako PNG ({EXPORT_DPI} DPI)",
            data=image_data,
            file_name=f"prawo_taylora_{file_years}_{month:02d}_{file_groups}{mode_suffix}.png",
            mime="image/png", on_click="ignore",
        )
    finally:
        plt.close(fig)
