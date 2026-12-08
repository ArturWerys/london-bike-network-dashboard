from io import BytesIO
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from config import format_hour_ranges

import numpy as np
import streamlit as st
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from config import MONTH_OPTIONS


# Matplotlib nie zawsze wykrywa czcionki zainstalowane dla użytkownika Windows.
if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
    user_fonts = Path(os.environ["LOCALAPPDATA"]) / "Microsoft/Windows/Fonts"
    for font_path in user_fonts.glob("SourceSansPro-*.ttf"):
        font_manager.fontManager.addfont(str(font_path))

EXPORT_DPI = 300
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
    excluded_high_mean_points=1,
    excluded_low_mean_points=0,
    binned=True,
    ax=None,
):
    """Wyświetl wykres prawa Taylora z chmurą stacji i dopasowaniem."""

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
    if selected_day_type == "Weekendy":
        cloud_color, fit_color = "#B39DDB", "#4A236B"
    elif selected_day_type == "Dni robocze":
        cloud_color, fit_color = "#80CBC4", "#00695C"
    else:
        cloud_color, fit_color = "#80C4E9", "#102A43"

    if standalone:
        fig, ax = plt.subplots(figsize=(10, 7))

    # Chmura punktów – poszczególne stacje
    ax.scatter(
        mean_values,
        variance_values,
        color=cloud_color,
        alpha=0.5,
        s=36,
        zorder=1,
        label="Poszczególne stacje"
    )

    if binned:

        # Punkty po binowaniu uwzględnione w dopasowaniu
        ax.scatter(
            mean_log[fit_mask],
            variance_log[fit_mask],
            color=fit_color,
            alpha=0.7,
            marker="D",
            s=70,
            zorder=3,
            label="Punkty po binowaniu logarytmicznym"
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
                label="Punkty pominięte w dopasowaniu"
            )

        # Dopasowana funkcja potęgowa
        ax.plot(
            x_fit,
            y_fit,
            color=fit_color,
            linewidth=2.5,
            zorder=2,
            label="Dopasowana funkcja"
        )

    else:
        # Dopasowana funkcja potęgowa
        ax.plot(
            x_fit,
            y_fit,
            color=fit_color,
            linewidth=2.5,
            zorder=2,
            label="Dopasowana funkcja"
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
    ax.legend(loc="upper left", frameon=False)
    ax.text(
        0.98, 0.02,
        fr"$\alpha = {alpha_str}$" + "\n" + fr"$R^2 = {r_squared_str}$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=18,
        color="black",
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
            st.download_button(
                f"Zapisz wykres jako PNG ({EXPORT_DPI} DPI)",
                data=image_data,
                file_name=f"prawo_taylora_{file_period}{weather_suffix}.png",
                mime="image/png",
                on_click="ignore",
            )
    finally:
        plt.close(fig)


def show_taylor_comparison(panels, **options):
    """Dwa niezależne dopasowania na wspólnej figurze do pobrania."""
    years = ", ".join(map(str, options["selected_years"]))
    period = (f"rok {years}" if len(options["selected_years"]) == 1 else f"lata {years}")
    if options["selected_month"] != MONTH_OPTIONS[0]:
        period = f"{options['selected_month'].lower()} {years}"
    title = f"Analiza prawa Taylora, {period}"
    if options["selected_hour_ranges"] is not None:
        title += f", {format_hour_ranges(options['selected_hour_ranges'])}"
    if options["selected_rain_option"] != "Wszystkie dni":
        title += f", {options['selected_rain_option'].lower()}"

    fig, axes = plt.subplots(2, 1, figsize=(10, 14), sharex=True, sharey=True)
    try:
        for ax, (day_type, data) in zip(axes, panels):
            if not show_taylor_chart(**data, **options, selected_day_type=day_type, ax=ax):
                st.warning(f"Nie można utworzyć porównania: {day_type.lower()}.")
                return
            ax.tick_params(labelbottom=True)
            ax.text(0.5, -0.19, day_type.lower(), transform=ax.transAxes,
                    ha="center", va="top", fontsize=18)
        fig.suptitle(title, fontsize=20, wrap=True)
        fig.tight_layout(h_pad=4)
        st.subheader(title)
        with BytesIO() as buffer:
            fig.savefig(buffer, format="png", dpi=EXPORT_DPI, bbox_inches="tight")
            image_data = buffer.getvalue()
        st.image(image_data, width=1000)
        file_years = "_".join(map(str, options["selected_years"]))
        month = MONTH_OPTIONS.index(options["selected_month"])
        st.download_button(
            f"Zapisz porównanie jako PNG ({EXPORT_DPI} DPI)",
            data=image_data,
            file_name=f"prawo_taylora_{file_years}_{month:02d}_robocze_weekendy.png",
            mime="image/png", on_click="ignore",
        )
    finally:
        plt.close(fig)
