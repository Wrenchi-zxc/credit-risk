import json
from pathlib import Path

import requests
import streamlit as st

from risk_pipeline import RELATIONS, entity_key, pipeline, read_pdfs


DEMO_COMPANY = "ООО «Северный Маяк»"
DEMO_DIR = Path(__file__).parent / "demo"


def report_markdown(company, report, legal, chunks, warnings):
    lines = [f"# {company}", "", f"**Уровень кредитного риска — {report.level.lower()}**", ""]
    for heading, findings in (("Финансы", report.findings), ("Судебные дела и связи", legal)):
        if findings:
            lines.extend([f"### {heading}", ""])
            for finding in findings:
                refs = " ".join(f"[И{ref}]" for ref in dict.fromkeys(finding.sources))
                lines.append(f"- {finding.detail} {refs}")
            lines.append("")
    if report.gaps or warnings:
        lines.extend(["", "### Ограничения анализа", ""])
        lines.extend(f"- {item}" for item in [*report.gaps, *warnings])
    if chunks:
        lines.extend(["", "### Источники", ""])
        for chunk in chunks:
            lines.extend(
                [f"**И{chunk['id']} · {chunk['file']} · с. {chunk['page']}**", "", f"> {chunk['text']}", ""]
            )
    return "\n".join(lines)


def graph_dot(graph, company):
    ids = {node: f"n{index}" for index, node in enumerate(graph)}
    colors = {"company": "#DCEAFE", "person": "#DFF5EA", "case": "#FDE7E7"}
    lines = [
        "digraph {",
        'rankdir=LR; bgcolor="#F7FAFC"',
        'node [shape=box, style="filled,rounded", color="#63748A", fontcolor="#16263B"]',
        'edge [color="#63748A"]',
    ]
    for node, data in graph.nodes(data=True):
        label = json.dumps(data["label"], ensure_ascii=False)
        color = "#BDD6FD" if node == entity_key(company) else colors[data["kind"]]
        lines.append(f'{ids[node]} [label={label}, fillcolor="{color}"]')
    edges = {(source, target, edge["relation"]) for source, target, edge in graph.edges(data=True)}
    for source, target, relation in sorted(edges):
        label = json.dumps(RELATIONS[relation], ensure_ascii=False)
        lines.append(f"{ids[source]} -> {ids[target]} [label={label}]")
    return "\n".join([*lines, "}"])


st.set_page_config(page_title="Анализ кредитных рисков", layout="wide")
st.title("Анализ кредитных рисков")
st.caption("Локальный GraphRAG по финансовым и юридическим PDF.")

company = st.text_input("Название компании как в документах", placeholder=DEMO_COMPANY).strip()
uploads = st.file_uploader("Документы PDF с текстовым слоем", type="pdf", accept_multiple_files=True)
start, demo = st.columns([1, 4])
analyze = start.button("Анализировать PDF", type="primary", disabled=not (company and uploads))
run_demo = demo.button("Запустить на примере")

if analyze or run_demo:
    st.session_state.pop("result", None)
    if run_demo:
        company = DEMO_COMPANY
        files = [(path.name, path.read_bytes()) for path in sorted(DEMO_DIR.glob("*.pdf"))]
    else:
        files = [(file.name, file.getvalue()) for file in uploads]
    chunks, warnings = read_pdfs(files)
    if not chunks:
        for warning in warnings:
            st.warning(warning)
        st.error("В документах нет доступного текста. Загрузите PDF с текстовым слоем.")
    else:
        try:
            with st.spinner("Ищу факты, строю граф и готовлю отчёт…"):
                result = pipeline.invoke({"company": company, "chunks": chunks})
            st.session_state["result"] = (result, warnings)
        except requests.RequestException as error:
            st.error(f"Не удалось связаться с Ollama. Проверьте адрес и запущенный сервер. {error}")
        except ValueError as error:
            st.error(f"Не удалось завершить анализ. {error}")

if "result" in st.session_state:
    result, warnings = st.session_state["result"]
    company = result["company"]
    report = result["report"]
    graph = result["graph"]
    legal = result["graph_findings"]
    refs = {ref for finding in [*report.findings, *legal] for ref in finding.sources}
    evidence = [chunk for chunk in result["chunks"] if chunk["id"] in refs]
    report_tab, graph_tab, sources_tab = st.tabs(["Отчёт", "Граф связей", "Источники"])

    with report_tab:
        st.markdown(report_markdown(company, report, legal, [], warnings))
        st.download_button(
            "Скачать отчёт",
            report_markdown(company, report, legal, evidence, warnings),
            file_name="risk-report.md",
            mime="text/markdown",
        )

    with graph_tab:
        if graph.number_of_edges():
            st.graphviz_chart(graph_dot(graph, company))
            if result["signals"]:
                st.markdown("\n".join(f"- {signal}" for signal in result["signals"]))
            for source, target, edge in graph.edges(data=True):
                chunk = result["chunks"][edge["ref"] - 1]
                label = f"{graph.nodes[source]['label']} → {RELATIONS[edge['relation']]} → {graph.nodes[target]['label']}"
                with st.expander(label):
                    st.caption(f"И{chunk['id']} · {chunk['file']} · с. {chunk['page']}")
                    st.text(edge["quote"])
        else:
            st.info("Связи с подтверждающими цитатами не найдены.")

    with sources_tab:
        visible_refs = refs | {chunk["id"] for chunk in result["retrieved"]} | set(result["graph_sources"])
        for chunk in result["chunks"]:
            if chunk["id"] in visible_refs:
                with st.expander(f"И{chunk['id']} · {chunk['file']} · с. {chunk['page']}"):
                    st.write(chunk["text"])
