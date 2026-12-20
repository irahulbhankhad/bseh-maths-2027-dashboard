"""Streamlit dashboard for the BSEH Mathematics 2027 PYQ Intelligence System."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "database" / "bseh_pyq.sqlite"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

CATEGORY_LABELS = {
    "A": "A — Exact Repetition",
    "B": "B — Modified Repetition",
    "C": "C — Conceptual Repetition",
    "D": "D — Related but Distinct",
}


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


@st.cache_data(ttl=15)
def load_papers(db_path_str: str) -> pd.DataFrame:
    with _open_readonly(Path(db_path_str)) as conn:
        return pd.read_sql_query(
            """
            SELECT
                paper_id,
                exam_year,
                paper_code,
                paper_set,
                total_pages,
                format_version,
                source_file
            FROM papers
            ORDER BY exam_year DESC, paper_set ASC
            """,
            conn,
        )


@st.cache_data(ttl=15)
def load_questions(db_path_str: str) -> pd.DataFrame:
    with _open_readonly(Path(db_path_str)) as conn:
        return pd.read_sql_query(
            """
            SELECT
                q.question_id,
                q.paper_id,
                p.exam_year,
                p.paper_set,
                q.source_page,
                q.question_no,
                q.section,
                q.marks,
                q.hindi_text,
                q.english_raw,
                q.english_std,
                q.math_latex,
                q.chapter,
                q.topic,
                q.subtopic,
                q.syllabus_status,
                q.verify_status
            FROM questions q
            INNER JOIN papers p ON p.paper_id = q.paper_id
            ORDER BY p.exam_year DESC, p.paper_set ASC, q.section ASC, q.question_no ASC
            """,
            conn,
        )


@st.cache_data(ttl=15)
def load_repetitions(db_path_str: str) -> pd.DataFrame:
    with _open_readonly(Path(db_path_str)) as conn:
        summary_df = pd.read_sql_query(
            """
            SELECT
                rg.group_id,
                rg.category,
                rg.chapter,
                rg.canonical_text,
                COUNT(rl.question_id) AS paper_occurrences,
                COUNT(DISTINCT p.exam_year) AS distinct_years
            FROM repetition_groups rg
            LEFT JOIN repetition_links rl ON rl.group_id = rg.group_id
            LEFT JOIN questions q ON q.question_id = rl.question_id
            LEFT JOIN papers p ON p.paper_id = q.paper_id
            GROUP BY rg.group_id, rg.category, rg.chapter, rg.canonical_text
            ORDER BY distinct_years DESC, paper_occurrences DESC, rg.category ASC, rg.group_id ASC
            """,
            conn,
        )
        if summary_df.empty:
            summary_df["years_appeared"] = pd.Series(dtype="str")
            summary_df["source_refs"] = pd.Series(dtype="str")
            return summary_df

        links_df = pd.read_sql_query(
            """
            SELECT
                rl.group_id,
                p.exam_year,
                p.paper_id,
                p.paper_set,
                q.question_no
            FROM repetition_links rl
            INNER JOIN questions q ON q.question_id = rl.question_id
            INNER JOIN papers p ON p.paper_id = q.paper_id
            ORDER BY rl.group_id ASC, p.exam_year ASC, p.paper_set ASC, q.question_no ASC
            """,
            conn,
        )

    years_map: dict[str, str] = {}
    refs_map: dict[str, str] = {}
    if not links_df.empty:
        for group_id, grp in links_df.groupby("group_id", sort=False):
            years = sorted({int(y) for y in grp["exam_year"].dropna().tolist()})
            years_map[str(group_id)] = ", ".join(str(y) for y in years)
            refs_map[str(group_id)] = ", ".join(
                f"{row.paper_id}:Q{row.question_no}" for row in grp.itertuples(index=False)
            )

    summary_df["years_appeared"] = summary_df["group_id"].map(years_map).fillna("")
    summary_df["source_refs"] = summary_df["group_id"].map(refs_map).fillna("")
    return summary_df


def _raw_file_status(exam_year: int, source_file: str) -> str:
    candidate = RAW_DATA_DIR / str(exam_year) / source_file
    if candidate.exists():
        return "Present"
    return "Not staged"


def main() -> None:
    st.set_page_config(
        page_title="BSEH Mathematics 2027 PYQ Intelligence",
        page_icon="📐",
        layout="wide",
    )

    st.title("BSEH Mathematics 2027 — PYQ Intelligence System")
    st.caption(
        "Class 10 Standard Mathematics previous-year question tracking (2023–2026) "
        "with strict separation between paper occurrences and distinct examination years."
    )

    if not DB_PATH.exists():
        st.error(
            f"Database not found at `{DB_PATH}`. "
            "Run `python src/init_db.py` to initialize and seed the database."
        )
        st.stop()

    with st.sidebar:
        st.header("Data Controls")
        if st.button("Refresh from SQLite", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.divider()
        st.markdown("**Database**")
        st.code(str(DB_PATH.relative_to(PROJECT_ROOT)), language="text")
        st.markdown("**Repetition Categories**")
        for desc in CATEGORY_LABELS.values():
            st.caption(desc)

    db_str = str(DB_PATH)
    papers_df = load_papers(db_str)
    questions_df = load_questions(db_str)
    repetitions_df = load_repetitions(db_str)

    tab_overview, tab_explorer, tab_repetition, tab_manifest = st.tabs(
        [
            "Overview",
            "Question Explorer",
            "Repetition Analytics",
            "Source Manifest",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Overview
    # ------------------------------------------------------------------
    with tab_overview:
        papers_logged = len(papers_df)
        years_covered = int(papers_df["exam_year"].nunique()) if not papers_df.empty else 0
        verified_questions = (
            int((questions_df["verify_status"] == "VERIFIED").sum())
            if not questions_df.empty
            else 0
        )
        recurring_groups = (
            int((repetitions_df["paper_occurrences"] >= 2).sum())
            if not repetitions_df.empty
            else 0
        )
        awaiting_verification = (
            int((questions_df["verify_status"] != "VERIFIED").sum())
            if not questions_df.empty
            else 0
        )

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Papers Logged", papers_logged)
        col2.metric("Years Covered", years_covered)
        col3.metric("Verified Questions", verified_questions)
        col4.metric("Recurring Groups", recurring_groups)
        col5.metric("Awaiting Verification", awaiting_verification)

        st.divider()

        if questions_df.empty:
            st.info(
                "All 7 verified source papers are seeded in the database. "
                "No extracted questions have been loaded yet — once questions are inserted into "
                "`questions` and manually linked in `repetition_links`, charts and analytics "
                "will populate here automatically."
            )
            year_summary = (
                papers_df.groupby(["exam_year", "format_version"], as_index=False)
                .agg(
                    papers_count=("paper_id", "count"),
                    sets=("paper_set", lambda s: ", ".join(sorted(s.dropna().unique()))),
                    total_pages=("total_pages", "sum"),
                )
                .sort_values("exam_year", ascending=False)
            )
            st.subheader("Seeded Paper Coverage by Year")
            st.dataframe(year_summary, width="stretch", hide_index=True)
        else:
            left, right = st.columns(2)
            with left:
                st.subheader("Questions by Examination Year")
                by_year = (
                    questions_df.groupby("exam_year", as_index=False)
                    .agg(
                        questions=("question_id", "count"),
                        total_marks=("marks", "sum"),
                    )
                    .sort_values("exam_year")
                )
                st.bar_chart(by_year.set_index("exam_year")["questions"])

            with right:
                st.subheader("Questions by Chapter")
                chapter_counts = (
                    questions_df.assign(
                        chapter=questions_df["chapter"].fillna("Unassigned").replace("", "Unassigned")
                    )
                    .groupby("chapter", as_index=False)
                    .agg(
                        questions=("question_id", "count"),
                        total_marks=("marks", "sum"),
                    )
                    .sort_values("total_marks", ascending=False)
                )
                st.dataframe(chapter_counts, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Tab 2: Question Explorer
    # ------------------------------------------------------------------
    with tab_explorer:
        st.subheader("Question Explorer")
        if questions_df.empty:
            st.info(
                "No questions found in `questions`. Insert extracted question records "
                "to enable filtering, searching, and export."
            )
        else:
            f1, f2, f3 = st.columns(3)
            year_options = sorted(questions_df["exam_year"].dropna().unique().tolist(), reverse=True)
            section_options = sorted(questions_df["section"].dropna().unique().tolist())
            chapter_series = questions_df["chapter"].fillna("Unassigned").replace("", "Unassigned")
            chapter_options = sorted(chapter_series.unique().tolist())
            marks_options = sorted(questions_df["marks"].dropna().unique().tolist())
            syllabus_options = sorted(questions_df["syllabus_status"].dropna().unique().tolist())

            with f1:
                selected_years = st.multiselect("Year", year_options, default=[])
                selected_sections = st.multiselect("Section", section_options, default=[])
            with f2:
                selected_chapters = st.multiselect("Chapter", chapter_options, default=[])
                selected_marks = st.multiselect("Marks", marks_options, default=[])
            with f3:
                selected_syllabus = st.multiselect("Syllabus Status", syllabus_options, default=[])
                search_text = st.text_input("Search question text", placeholder="e.g. quadratic, sin, median")

            filtered = questions_df.copy()
            filtered["_chapter_clean"] = chapter_series

            if selected_years:
                filtered = filtered[filtered["exam_year"].isin(selected_years)]
            if selected_sections:
                filtered = filtered[filtered["section"].isin(selected_sections)]
            if selected_chapters:
                filtered = filtered[filtered["_chapter_clean"].isin(selected_chapters)]
            if selected_marks:
                filtered = filtered[filtered["marks"].isin(selected_marks)]
            if selected_syllabus:
                filtered = filtered[filtered["syllabus_status"].isin(selected_syllabus)]
            if search_text.strip():
                needle = search_text.strip().lower()
                mask = (
                    filtered["english_std"].fillna("").str.lower().str.contains(needle, regex=False)
                    | filtered["chapter"].fillna("").str.lower().str.contains(needle, regex=False)
                    | filtered["question_id"].fillna("").str.lower().str.contains(needle, regex=False)
                )
                filtered = filtered[mask]

            display_cols = [
                "question_id",
                "exam_year",
                "paper_set",
                "section",
                "marks",
                "chapter",
                "english_std",
                "verify_status",
            ]
            st.caption(f"Showing {len(filtered)} of {len(questions_df)} questions")
            st.dataframe(filtered[display_cols], width="stretch", hide_index=True)

            st.download_button(
                label="Download Filtered Questions (CSV)",
                data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
                file_name="filtered_questions.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # Tab 3: Repetition Analytics
    # ------------------------------------------------------------------
    with tab_repetition:
        st.subheader("Repetition Analytics")
        st.caption(
            "`paper_occurrences` counts total occurrences across sets/papers; "
            "`distinct_years` counts distinct examination years so same-year multi-set "
            "repeats (e.g., 2023 Sets A–D) never inflate cross-year frequency."
        )

        if repetitions_df.empty:
            st.info(
                "No repetition groups logged yet. Run `python src/similarity_engine.py` "
                "after loading questions to generate candidate matches for manual review, "
                "then insert verified groups into `repetition_groups` and `repetition_links`."
            )
        else:
            r1, r2, r3 = st.columns(3)
            cat_options = sorted(repetitions_df["category"].dropna().unique().tolist())
            rep_chapter_series = repetitions_df["chapter"].fillna("Unassigned").replace("", "Unassigned")
            rep_chapter_options = sorted(rep_chapter_series.unique().tolist())
            max_years = max(int(repetitions_df["distinct_years"].max()), 1)

            with r1:
                selected_cats = st.multiselect("Category", cat_options, default=[])
            with r2:
                selected_rep_chapters = st.multiselect("Chapter", rep_chapter_options, default=[])
            with r3:
                min_distinct_years = st.slider(
                    "Minimum Distinct Years",
                    min_value=0,
                    max_value=max_years,
                    value=0,
                )

            rep_filtered = repetitions_df.copy()
            rep_filtered["_chapter_clean"] = rep_chapter_series
            if selected_cats:
                rep_filtered = rep_filtered[rep_filtered["category"].isin(selected_cats)]
            if selected_rep_chapters:
                rep_filtered = rep_filtered[rep_filtered["_chapter_clean"].isin(selected_rep_chapters)]
            rep_filtered = rep_filtered[rep_filtered["distinct_years"] >= min_distinct_years]

            rep_display_cols = [
                "group_id",
                "category",
                "chapter",
                "canonical_text",
                "paper_occurrences",
                "distinct_years",
                "years_appeared",
                "source_refs",
            ]
            st.caption(f"Showing {len(rep_filtered)} of {len(repetitions_df)} repetition groups")
            st.dataframe(rep_filtered[rep_display_cols], width="stretch", hide_index=True)

            st.download_button(
                label="Download Repetition Analytics (CSV)",
                data=rep_filtered[rep_display_cols].to_csv(index=False).encode("utf-8"),
                file_name="repetition_analytics.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # Tab 4: Source Manifest
    # ------------------------------------------------------------------
    with tab_manifest:
        st.subheader("Source Manifest")
        manifest_df = papers_df.copy()
        manifest_df["raw_file_status"] = [
            _raw_file_status(int(row.exam_year), str(row.source_file))
            for row in manifest_df.itertuples(index=False)
        ]

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Source Papers", len(manifest_df))
        m2.metric("Total Pages", int(manifest_df["total_pages"].fillna(0).sum()))
        m3.metric("Raw Files Staged", int((manifest_df["raw_file_status"] == "Present").sum()))

        st.dataframe(manifest_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
