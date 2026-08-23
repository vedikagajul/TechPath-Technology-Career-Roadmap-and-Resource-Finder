"""TechPath: a data-driven technology career roadmap demo."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from ml.preprocess import FEATURE_COLUMNS, data_quality_report
from ml.recommend import recommendation_explanation, recommend_careers
from ml.train_model import train_models
from utils.data_loader import (
    load_careers, load_certifications, load_courses, load_dataset,
    load_projects, load_resources, load_videos,
)
from utils.helpers import career_matches, field, filter_items, unique_values

st.set_page_config(page_title="TechPath", page_icon="🚀", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#172033; --muted:#637086; --blue:#2554d9; --violet:#7046c7; --mint:#dff8ef; --line:#e1e7f0; }
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; color:var(--ink); }
[data-testid="stAppViewContainer"] { background:linear-gradient(135deg,#f6f9ff 0%,#ffffff 52%,#f2fbf8 100%); }
[data-testid="stSidebar"] { background:#172033; }
[data-testid="stSidebar"] * { color:#f5f8ff; }
.hero { padding:2.5rem 2.8rem; border-radius:18px; background:linear-gradient(120deg,#172033,#2554d9 65%,#7046c7); color:white; margin-bottom:1.5rem; }
.hero h1, .hero p { color:white; }
.hero h1 { font-size:3.2rem; margin:0; }
.kicker { color:#b9f4df; font-weight:700; letter-spacing:.08em; text-transform:uppercase; font-size:.8rem; }
.card { background:white; border:1px solid var(--line); border-radius:12px; padding:1.2rem; min-height:210px; box-shadow:0 6px 22px rgba(35,55,90,.06); margin-bottom:1rem; }
.card h3 { margin-top:0; }
.pill { display:inline-block; border-radius:99px; padding:.25rem .65rem; background:#eaf0ff; color:#2347ad; font-size:.78rem; font-weight:700; margin:.15rem .15rem .15rem 0; }
.timeline { border-left:3px solid #8ca7ef; padding-left:1.4rem; margin:1rem 0 1.5rem 1rem; }
.stage { position:relative; background:white; border:1px solid var(--line); border-radius:10px; padding:1rem 1.2rem; margin-bottom:1rem; }
.stage:before { content:''; position:absolute; width:13px; height:13px; border-radius:50%; background:#2554d9; left:-1.92rem; top:1.3rem; border:3px solid #f6f9ff; }
.small { color:var(--muted); font-size:.9rem; }
.notice { background:#fff8df; border-left:4px solid #e0a400; padding:.8rem 1rem; border-radius:6px; color:#604b00; }
</style>
""", unsafe_allow_html=True)

careers = load_careers()
career_by_name = {career.get("name"): career for career in careers}
career_names = list(career_by_name)
resources = load_resources()
courses = load_courses()
certifications = load_certifications()
projects = load_projects()
videos = load_videos()

if "page" not in st.session_state:
    st.session_state.page = "Home"
if "selected_career" not in st.session_state:
    st.session_state.selected_career = career_names[0] if career_names else ""


def go(page, career=None):
    st.session_state.page = page
    if career:
        st.session_state.selected_career = career
    st.rerun()


def link_button(label, url):
    if url:
        st.link_button(label, url, use_container_width=True)
    else:
        st.caption("Link unavailable")


def optional_link_button(label, url, unavailable_text="Reference not available"):
    if url:
        st.link_button(label, url, use_container_width=True)
    else:
        st.caption(unavailable_text)


def career_selector(label="Choose a career"):
    if not career_names:
        st.warning("Career data is unavailable right now.")
        return ""
    current = st.session_state.selected_career if st.session_state.selected_career in career_names else career_names[0]
    return st.selectbox(label, career_names, index=career_names.index(current))


def career_card(career):
    with st.container(border=True):
        st.markdown(f"### {career.get('icon', '💡')} {field(career, 'name')}")
        st.write(field(career, "short_description"))
        st.caption("Key skills: " + ", ".join(career.get("skills", [])[:4]))
        st.markdown(f"<span class='pill'>{field(career, 'difficulty')}</span>", unsafe_allow_html=True)
        if st.button("Explore Career", key=f"career-{career.get('id')}", use_container_width=True):
            go("Career Details", career.get("name", ""))


def roadmap_block(career):
    stages = career.get("roadmap_stages", [])
    st.markdown("<div class='timeline'>", unsafe_allow_html=True)
    for number, stage in enumerate(stages, 1):
        level = "Beginner" if number <= max(2, len(stages) // 3) else "Intermediate" if number <= max(4, 2 * len(stages) // 3) else "Advanced"
        st.markdown(f"<div class='stage'><strong>Stage {number}: {stage}</strong><br><span class='small'>{level}</span></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def show_resource_cards(items):
    if not items:
        st.info("No matching resources found.")
        return
    for item in items:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"### {field(item, 'title')}")
                st.write(field(item, "description"))
                st.caption(f"{field(item, 'provider')}  ·  {field(item, 'career')}  ·  {field(item, 'skill')}")
                st.markdown(f"<span class='pill'>{field(item, 'type')}</span> <span class='pill'>{field(item, 'difficulty')}</span> <span class='pill'>{'Free' if item.get('free') else 'Paid'}</span>", unsafe_allow_html=True)
                st.caption("Why useful: " + field(item, "why_useful"))
            with right:
                link_button("View Resource", item.get("url", ""))
                if item.get("github"):
                    link_button("View on GitHub", item["github"])


def show_course_cards(items):
    if not items:
        st.info("No matching courses found.")
        return
    for item in items:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"### {field(item, 'title')}")
                st.write(field(item, "description"))
                st.caption(f"{field(item, 'provider')}  ·  {field(item, 'skill')}  ·  {field(item, 'difficulty')}")
                st.markdown(f"<span class='pill'>{field(item, 'free_or_paid')}</span> <span class='pill'>{'Certificate available' if item.get('certificate_available') else 'No certificate listed'}</span>", unsafe_allow_html=True)
                st.caption(f"Duration: {field(item, 'duration')}  |  Price: {field(item, 'price')}")
            with right:
                link_button("View Course", item.get("url", ""))


def show_certification_cards(items):
    if not items:
        st.info("No matching certifications found.")
        return
    for item in items:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"### {field(item, 'name')}")
                st.write(field(item, "description"))
                st.caption(f"{field(item, 'provider')}  ·  {field(item, 'career')}  ·  {field(item, 'skill')}")
                st.markdown(f"<span class='pill'>{field(item, 'free_or_paid')}</span> <span class='pill'>{field(item, 'difficulty')}</span>", unsafe_allow_html=True)
                st.caption(f"Price: {field(item, 'price')}  |  Duration: {field(item, 'duration')}")
            with right:
                link_button("View Certification", item.get("url", ""))


def show_project_cards(items):
    if not items:
        st.info("No matching projects found.")
        return
    colors = {"Beginner": "🟢", "Intermediate": "🟡", "Advanced": "🔴"}
    for item in items:
        with st.expander(f"{colors.get(item.get('difficulty'), '🔹')} {field(item, 'title')} · {field(item, 'difficulty')}"):
            career_name = career_by_name.get(item.get("career"), {}).get("name", item.get("career", "Career"))
            st.caption(f"Career: {career_name}")
            st.write(field(item, "description"))
            st.markdown(f"**Problem:** {field(item, 'problem_statement')}")
            st.write("**Skills:** " + ", ".join(item.get("skills_required", [])))
            st.write("**Technologies:** " + ", ".join(item.get("technologies", [])))
            st.write("**Expected outcome:** " + field(item, "expected_outcome"))
            buttons = st.columns(3)
            with buttons[0]:
                optional_link_button("🔗 GitHub Code / Reference", item.get("github_reference"))
            with buttons[1]:
                optional_link_button("▶️ Tutorial", item.get("tutorial_url"), "Tutorial not available")
            with buttons[2]:
                resource_names = item.get("additional_resources", item.get("suggested_resources", []))
                matched = next((resource for resource in resources if resource.get("title") in resource_names), None)
                optional_link_button("📚 Resources", matched.get("url") if matched else None)
            resource_names = item.get("additional_resources", item.get("suggested_resources", []))
            st.caption("Additional resources: " + ", ".join(resource_names))


def show_video_cards(items):
    if not items:
        st.info("No matching video resources found.")
        return
    for item in items:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"### {field(item, 'title')}")
                st.write(field(item, "description"))
                st.caption(f"{field(item, 'platform')}  ·  {field(item, 'career')}  ·  {field(item, 'skill')}")
                st.markdown(f"<span class='pill'>{field(item, 'difficulty')}</span> <span class='pill'>{field(item, 'free_or_paid')}</span>", unsafe_allow_html=True)
            with right:
                optional_link_button("▶️ Watch Video", item.get("url"), "Video not available")


def page_home():
    st.markdown("<div class='hero'><div class='kicker'>Technology career roadmap & resource finder</div><h1>TechPath 🚀</h1><p>Your roadmap to a technology career.</p><p>Explore career roadmaps, learning resources, GitHub repositories, courses, certifications and project ideas, all in one place.</p></div>", unsafe_allow_html=True)
    first, second = st.columns(2)
    with first:
        st.subheader("🎯 I Know My Career")
        st.write("Explore a focused roadmap and curated resources for a career you already have in mind.")
        if st.button("Explore Careers", type="primary", use_container_width=True):
            go("Explore Careers")
    with second:
        st.subheader("🤖 Help Me Choose")
        st.write("Answer a short questionnaire and receive three educational career matches.")
        if st.button("Find My Career", use_container_width=True):
            go("Find My Career")
    st.divider()
    st.subheader("Six paths to begin with")
    for start in range(0, len(careers), 3):
        columns = st.columns(3)
        for column, career in zip(columns, careers[start:start + 3]):
            with column:
                career_card(career)


def page_explore():
    st.title("Explore Careers")
    st.write("Browse the six starting points in the TechPath library.")
    search = st.text_input("Search careers", placeholder="Try Python, data, security...")
    shown = [career for career in careers if not search or search.lower() in str(career).lower()]
    for start in range(0, len(shown), 3):
        columns = st.columns(3)
        for column, career in zip(columns, shown[start:start + 3]):
            with column:
                career_card(career)
    if not shown:
        st.info("No careers match that search.")


def page_details():
    st.title("Career Details")
    selected = career_selector()
    career = career_by_name.get(selected)
    if not career:
        st.warning("Career details are unavailable.")
        return
    st.markdown(f"## {career.get('icon', '💡')} {career.get('name')}")
    st.write(career.get("detailed_description", ""))
    st.info("What they do: " + field(career, "what_they_do"))
    st.subheader("Required skills")
    st.write(" ".join(f"`{skill}`" for skill in career.get("skills", [])))
    st.subheader("Career roadmap")
    roadmap_block(career)
    matching_resources = [item for item in resources if career_matches(item, career.get("id"))]
    matching_courses = [item for item in courses if item.get("career") == career.get("id")]
    matching_certs = [item for item in certifications if item.get("career") == career.get("id")]
    matching_projects = [item for item in projects if item.get("career") == career.get("id")]
    tabs = st.tabs(["Resources", "Courses", "Certifications", "Projects"])
    with tabs[0]: show_resource_cards(matching_resources)
    with tabs[1]: show_course_cards(matching_courses)
    with tabs[2]: show_certification_cards(matching_certs)
    with tabs[3]: show_project_cards(matching_projects)


def page_roadmaps():
    st.title("Career Roadmaps")
    st.write("Move from foundations to practical work in a sequence that makes the next step visible.")
    selected = career_selector()
    career = career_by_name.get(selected)
    if career:
        st.markdown(f"### {career.get('icon', '💡')} {selected}")
        roadmap_block(career)


def page_resources():
    st.title("Learning Resources")
    st.write("Search across documentation, tutorials, practice sites, notes, and curated GitHub repositories.")
    search = st.text_input("Search resources", placeholder="Search title, skill, description...")
    a, b, c, d = st.columns(4)
    with a: career = st.selectbox("Career", unique_values(resources, "career"))
    with b: skill = st.selectbox("Skill", unique_values(resources, "skill"))
    with c: kind = st.selectbox("Type", unique_values(resources, "type"))
    with d: difficulty = st.selectbox("Difficulty", unique_values(resources, "difficulty"))
    price = st.selectbox("Access", ["All", "Free", "Paid"])
    filters = {"career": career, "skill": skill, "type": kind, "difficulty": difficulty}
    filtered = filter_items(resources, search, filters, ["title", "description", "skill", "career"])
    if price != "All": filtered = [item for item in filtered if ("Free" if item.get("free") else "Paid") == price]
    st.caption(f"{len(filtered)} resource(s)")
    show_resource_cards(filtered)


def page_courses():
    st.title("📚 Learning Courses")
    a, b, c, d = st.columns(4)
    with a: career = st.selectbox("Career", unique_values(courses, "career"))
    with b: skill = st.selectbox("Skill", unique_values(courses, "skill"))
    with c: access = st.selectbox("Free or Paid", ["All", "Free", "Paid"])
    with d: difficulty = st.selectbox("Difficulty", unique_values(courses, "difficulty"))
    filters = {"career": career, "skill": skill, "difficulty": difficulty}
    filtered = filter_items(courses, filters=filters)
    if access != "All": filtered = [item for item in filtered if item.get("free_or_paid") == access]
    st.caption(f"{len(filtered)} course(s)")
    show_course_cards(filtered)


def page_certifications():
    st.title("🎓 Certifications")
    a, b, c, d = st.columns(4)
    with a: career = st.selectbox("Career", unique_values(certifications, "career"))
    with b: skill = st.selectbox("Skill", unique_values(certifications, "skill"))
    with c: access = st.selectbox("Free or Paid", ["All", "Free", "Paid"])
    with d: difficulty = st.selectbox("Difficulty", unique_values(certifications, "difficulty"))
    filters = {"career": career, "skill": skill, "difficulty": difficulty}
    filtered = filter_items(certifications, filters=filters)
    if access != "All": filtered = [item for item in filtered if item.get("free_or_paid") == access]
    st.subheader("FREE AND PAID CERTIFICATIONS")
    show_certification_cards(filtered)


def page_projects():
    st.title("🛠️ Build Your Skills Through Projects")
    st.write("Understand the problem → learn the skills → study the reference → follow a tutorial → build your own version → customize it → add it to your portfolio.")
    a, b = st.columns(2)
    career_options = ["All"] + career_names
    career = st.selectbox("Career", career_options)
    with b: difficulty = st.selectbox("Difficulty", unique_values(projects, "difficulty"))
    career_id = next((item.get("id") for item in careers if item.get("name") == career), "All")
    filtered = filter_items(projects, filters={"career": career_id, "difficulty": difficulty})
    st.caption(f"{len(filtered)} project(s)")
    show_project_cards(filtered)


def page_videos():
    st.title("▶️ Video Learning Resources")
    st.write("Use these curated video lessons for concepts, roadmaps, and project walkthroughs.")
    a, b, c = st.columns(3)
    with a: career = st.selectbox("Career", unique_values(videos, "career"))
    with b: skill = st.selectbox("Skill", unique_values(videos, "skill"))
    with c: difficulty = st.selectbox("Difficulty", unique_values(videos, "difficulty"))
    filtered = filter_items(videos, filters={"career": career, "skill": skill, "difficulty": difficulty})
    st.caption(f"{len(filtered)} video resource(s)")
    show_video_cards(filtered)


def page_recommend():
    st.title("🤖 Find Your Career")
    st.write("Not sure which technology career is right for you? Answer a few questions and let our simple ML model suggest careers based on your interests and preferences.")
    st.markdown("<div class='notice'>This is a demonstration model trained on a sample dataset. Matches are educational guidance, not a scientifically validated career assessment.</div>", unsafe_allow_html=True)
    st.subheader("Rate each area")
    scale = {1: "Not Interested", 2: "Slightly Interested", 3: "Neutral", 4: "Interested", 5: "Very Interested"}
    questions = {
        "AI": "Artificial Intelligence", "Data": "Working with data", "Coding": "Coding", "Security": "Cybersecurity", "Testing": "Testing software", "Cloud": "Cloud / infrastructure",
        "Python": "Python", "Math": "Mathematics", "Statistics": "Statistics", "SQL": "SQL", "Web": "Web development", "Networking": "Networking", "ProblemSolving": "Problem solving",
    }
    answers = {}
    columns = st.columns(2)
    for index, (key, label) in enumerate(questions.items()):
        with columns[index % 2]:
            answers[key] = st.slider(label, 1, 5, 3, format="%d - " + "%s" % scale[3], key=f"rating-{key}")
    if st.button("🎯 Recommend My Career", type="primary", use_container_width=True):
        try:
            st.session_state.recommendations = recommend_careers(answers)
            st.session_state.answers = answers
        except (ValueError, KeyError, RuntimeError) as error:
            st.error(f"Recommendation is temporarily unavailable: {error}")
    recommendations = st.session_state.get("recommendations", [])
    if recommendations:
        st.divider()
        st.subheader("Top 3 Career Recommendations")
        for index, result in enumerate(recommendations):
            career = career_by_name.get(result["career"], {})
            icon = ["🥇", "🥈", "🥉"][index]
            with st.container(border=True):
                left, right = st.columns([4, 1])
                with left:
                    st.markdown(f"### {icon} {result['career']}")
                    st.write(recommendation_explanation(st.session_state.answers, result["career"]))
                    st.caption("Matching skills: " + ", ".join(career.get("skills", [])[:5]))
                with right:
                    st.metric("Career match", f"{result['match']:.1f}%")
                    if st.button("Explore", key=f"recommend-{index}"):
                        go("Career Details", result["career"])


def page_insights():
    st.title("Data Insights")
    data = load_dataset()
    report = data_quality_report(data)
    if data.empty:
        st.error("The recommendation dataset is unavailable.")
        return
    one, two, three = st.columns(3)
    one.metric("Rows", report["rows"])
    two.metric("Features", len(FEATURE_COLUMNS))
    three.metric("Duplicate rows", report["duplicates"])
    st.write("The dataset contains 1–5 ratings for interests and foundational skills. It is balanced across the six demonstration careers.")
    tab1, tab2, tab3 = st.tabs(["Career distribution", "Average ratings", "Data quality"])
    with tab1:
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.countplot(data=data, y="Career", order=data["Career"].value_counts().index, palette="viridis", ax=ax)
        ax.set_xlabel("Number of examples"); ax.set_ylabel(""); fig.tight_layout(); st.pyplot(fig)
    with tab2:
        averages = data.groupby("Career")[FEATURE_COLUMNS].mean().T
        fig, ax = plt.subplots(figsize=(11, 5))
        sns.heatmap(averages, cmap="YlGnBu", annot=False, ax=ax)
        ax.set_xlabel("Career"); ax.set_ylabel("Feature"); fig.tight_layout(); st.pyplot(fig)
    with tab3:
        st.write("Missing values")
        st.dataframe(pd.DataFrame.from_dict(report["missing"], orient="index", columns=["Missing"]), use_container_width=True)
        st.write("Sample rows")
        st.dataframe(data.head(), use_container_width=True)
    st.subheader("Model performance")
    try:
        results = train_models()
        rows = []
        for name, values in results["metrics"].items():
            rows.append({"Model": name, **{key.title(): f"{value:.1%}" for key, value in values.items()}})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"Random Forest is the final recommendation model. Best validation F1 in this run: {results['best_name']}.")
    except ValueError as error:
        st.error(str(error))


def page_about():
    st.title("About TechPath")
    st.write("TechPath is a simple college demonstration that brings career roadmaps, learning resources, and a transparent sample ML recommender into one Streamlit app.")
    st.subheader("How it works")
    st.write("JSON files drive the career library. The CSV contains synthetic but logically consistent 1–5 ratings. The recommendation page trains a Random Forest on those ratings and returns the top three probability estimates.")
    st.subheader("Important limitation")
    st.warning("Recommendations depend on a small sample dataset and selected ratings. They are intended for educational guidance, not professional career assessment.")
    st.subheader("Data-driven by design")
    st.write("Add careers, resources, courses, certifications, and projects in the data files. Use the same career IDs and dataset labels to extend the demonstration with minimal code changes.")


with st.sidebar:
    st.markdown("# TechPath 🚀")
    st.caption("Find a direction. Build the path.")
    pages = ["Home", "Explore Careers", "Career Roadmaps", "Resources", "Videos", "Courses", "Certifications", "Projects", "Find My Career", "Data Insights", "About"]
    sidebar_page = st.session_state.page if st.session_state.page in pages else "Home"
    selected_page = st.radio("Navigation", pages, index=pages.index(sidebar_page), label_visibility="collapsed")
    if selected_page != sidebar_page:
        st.session_state.page = selected_page
        st.rerun()
    st.divider()
    st.caption("Local demo · No accounts · No API keys")

page_functions = {
    "Home": page_home, "Explore Careers": page_explore, "Career Details": page_details,
    "Career Roadmaps": page_roadmaps, "Resources": page_resources, "Videos": page_videos, "Courses": page_courses,
    "Certifications": page_certifications, "Projects": page_projects, "Find My Career": page_recommend,
    "Data Insights": page_insights, "About": page_about,
}
page_functions.get(st.session_state.page, page_home)()
