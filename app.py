import pandas as pd
import streamlit as st

from config import (
    DATA_DIR,
    DAY_TYPE_OPTIONS,
    HOUR_RANGES,
    MIN_MEAN,
    MONTH_OPTIONS,
    PAGE_TITLE,
    TIME_WINDOW_OPTIONS,
    RAIN_OPTIONS,
)
from data_preparation import (
    filter_low_values,
    get_available_years,
    load_rides_data,
    prepare_daily_counts,
)
from log_binning_aw import log_binning_aw
from station_filters import get_present_excluded_stations
from taylors_law_chart import show_taylor_chart, show_taylor_comparison


def show_parameter(column, label, value):
    """Wyświetl pojedynczy parametr w podanej kolumnie."""
    with column:
        st.caption(label)
        st.markdown(f"**{value}**")


def update_time_windows():
    """Pełny dzień i konkretne przedziały wybieramy rozłącznie."""
    selected = st.session_state["selected_time_windows"]
    previous = st.session_state.get("previous_time_windows", [TIME_WINDOW_OPTIONS[0]])
    full_day = TIME_WINDOW_OPTIONS[0]
    if full_day in selected and len(selected) > 1:
        selected = (
            [window for window in selected if window != full_day]
            if full_day in previous else [full_day]
        )
    st.session_state["selected_time_windows"] = selected
    st.session_state["previous_time_windows"] = selected.copy()


def main():
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    st.title(PAGE_TITLE)

    available_years = get_available_years(DATA_DIR)
    if not available_years:
        st.warning("Brak dostępnych danych do analizy.")
        return

    # Podział strony na dwie kolumny o równych szerokościach
    col_data_filters, col_fit_filters = st.columns([1, 1], gap="large")

    # Zakres danych
    with col_data_filters:
        st.subheader("Zakres danych")

        if "selected_years" not in st.session_state:
            st.session_state["selected_years"] = [available_years[-1]]

        selected_years = sorted(st.pills(
            "Lata:",
            options=available_years,
            selection_mode="multi",
            key="selected_years",
        ))
        if not selected_years:
            st.info("Wybierz przynajmniej jeden rok, aby uruchomić analizę.")

        selected_month = st.pills(
            "Miesiąc:",
            options=MONTH_OPTIONS,
            selection_mode="single",
            default=MONTH_OPTIONS[0],
            required=True,
            key="selected_month",
        )
        compare_days = st.checkbox("Dni robocze i weekendy na jednym wykresie")
        selected_day_type = st.selectbox("Rodzaj dnia:", DAY_TYPE_OPTIONS, disabled=compare_days)
        if "selected_time_windows" not in st.session_state:
            st.session_state["selected_time_windows"] = [TIME_WINDOW_OPTIONS[0]]
        selected_time_windows = st.pills(
            "Godziny:",
            options=TIME_WINDOW_OPTIONS,
            selection_mode="multi",
            key="selected_time_windows",
            on_change=update_time_windows,
            help="Wybrane przedziały są analizowane łącznie. Pełny dzień obejmuje wszystkie godziny.",
        )
        if not selected_time_windows:
            st.info("Wybierz przynajmniej jeden przedział godzinowy, aby uruchomić analizę.")

        selected_rain_option = st.radio(
            "Warunki pogodowe:",
            options=RAIN_OPTIONS,
            index=0,
            horizontal=True,
        )

    # Parametry dopasowania
    with col_fit_filters:
        st.subheader("Rodzaj dopasowania")

        selected_type = st.segmented_control(
            "Rodzaj dopasowania:",
            options=["Z binowaniem", "Bez binowania"],
            selection_mode="single",
            default="Z binowaniem",
            required=True,
            label_visibility="collapsed",
            key="selected_type",
        )

        excluded_high_mean_points = 0
        excluded_low_mean_points = 0

        if selected_type == "Z binowaniem":

            st.subheader("Parametry binowania")

            binning_factor = st.number_input(
                "Współczynnik binowania a:",
                min_value=1.05,
                max_value=3.0,
                value=1.4,
                step=0.05,
            )

            excluded_high_mean_points = st.number_input(
                "Liczba pomijanych w dopasowaniu punktów o największej średniej:",
                min_value=0,
                max_value=10,
                value=1,
                step=1,
            )

            excluded_low_mean_points = st.number_input(
                "Liczba pomijanych w dopasowaniu punktów o najmniejszej średniej:",
                min_value=0,
                max_value=10,
                value=0,
                step=1,
            )
            

        else:
            st.subheader("Parametry dopasowania bez binowania")

        st.subheader("Filtracja danych")
        
        min_mean = st.number_input(
            "Minimalna średnia:",
            min_value=0.0,
            value=MIN_MEAN,
            step=0.01,
            format="%.2f",
            key="min_mean",
            help="Minimalna wariancja automatycznie przyjmuje tę samą wartość.",
        )

    run_analysis = st.button(
        "Uruchom analizę", type="primary",
        disabled=not selected_years or not selected_time_windows,
    )

    # Wyświetlenie danych i wybranych parametrów po uruchomieniu analizy
    if run_analysis:
        rides_data = load_rides_data(str(DATA_DIR), tuple(selected_years))

        # Sprawdzenie wykluczonych stacji
        present_excluded_stations = get_present_excluded_stations(
            rides_data, selected_years
        )

        rides_data_filtered = rides_data[~pd.to_numeric(rides_data["start_station_id"], errors="coerce").isin(present_excluded_stations)]

        month_number = MONTH_OPTIONS.index(selected_month) or None

        hour_ranges = (
            None if TIME_WINDOW_OPTIONS[0] in selected_time_windows else [
                hours for label, hours in zip(TIME_WINDOW_OPTIONS, HOUR_RANGES)
                if label in selected_time_windows
            ]
        )

        day_types = ["Dni robocze", "Weekendy"] if compare_days else [selected_day_type]
        panels = []
        chart_options = dict(
            selected_years=selected_years,
            selected_month=selected_month,
            selected_hour_ranges=hour_ranges,
            selected_rain_option=selected_rain_option,
            excluded_high_mean_points=excluded_high_mean_points,
            excluded_low_mean_points=excluded_low_mean_points,
            binned=selected_type == "Z binowaniem",
        )
        for day_type in day_types:
            period_rides, daily_counts = prepare_daily_counts(
                rides_data_filtered, selected_years, month_number,
                day_type=day_type, hour_ranges=hour_ranges,
                selected_rain_option=selected_rain_option,
            )
            mean_and_variance_counts = pd.DataFrame({
                "mean_count": daily_counts.mean(axis=1),
                "variance": daily_counts.var(axis=1, ddof=0),
            }).reset_index()
            chart_data, min_variance = filter_low_values(
                mean_and_variance_counts, min_mean=min_mean
            )
            st.write(f"**{day_type}**")
            st.write(f"Liczba przejazdów: {len(period_rides):,}")
            st.write(f"Liczba stacji: {period_rides['start_station_id'].nunique()}")
            st.write(f"Liczba analizowanych dni: {len(daily_counts.columns)}")
            if chart_data.empty:
                st.warning(f"{day_type}: brak danych spełniających progi analizy.")
                continue
            data = dict(mean_values=chart_data["mean_count"],
                        variance_values=chart_data["variance"])
            if selected_type == "Z binowaniem":
                data["mean_log"], data["variance_log"] = log_binning_aw(
                    chart_data["mean_count"], chart_data["variance"], binning_factor
                )
            panels.append((day_type, data))

        if compare_days:
            if len(panels) == 2:
                show_taylor_comparison(panels, **chart_options)
            else:
                st.warning("Porównanie wymaga danych dla dni roboczych i weekendów.")
        elif panels:
            show_taylor_chart(**panels[0][1], **chart_options,
                              selected_day_type=selected_day_type)

        with st.container(border=True):
            st.markdown("**Parametry analizy**")

            # Zakres danych
            col1, col2, col3, col4, col5 = st.columns(5)
            show_parameter(col1, "Lata", ", ".join(str(year) for year in selected_years))
            show_parameter(col2, "Miesiąc", selected_month)
            show_parameter(col3, "Rodzaj dnia", "Dni robocze i weekendy" if compare_days else selected_day_type)
            show_parameter(col4, "Godziny", ", ".join(
                label for label in TIME_WINDOW_OPTIONS if label in selected_time_windows
            ))
            show_parameter(col5, "Pogoda", selected_rain_option)

            st.divider()

            # Parametry dopasowania
            col1, col2, col3 = st.columns(3)
            if selected_type == "Z binowaniem":
                show_parameter(col1, "Współczynnik a", f"{binning_factor:.2f}")
            show_parameter(
                col2,
                "Pominięte punkty o największej wartości średniej",
                excluded_high_mean_points,
            )
            show_parameter(
                col3,
                "Pominięte punkty o najmniejszej wartości średniej",
                excluded_low_mean_points,
            )

            col1, col2 = st.columns(2)
            show_parameter(col1, "Minimalna średnia", f"{min_mean:g}")
            show_parameter(col2, "Minimalna wariancja ", f"{min_variance:g}")

    st.divider()

    st.markdown(
        """
        <div style="text-align: center; color: #888; font-size: 15px;">
            Opracowanie: Artur Werys<br>
            Politechnika Warszawska · Wydział Fizyki · 2026
        </div>
        """,
        unsafe_allow_html=True
    )
    
if __name__ == "__main__":
    main()
