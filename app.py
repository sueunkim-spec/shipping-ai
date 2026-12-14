import io
import re
import zipfile
import fitz  # PyMuPDF
import pandas as pd
import streamlit as st
from rapidocr_onnxruntime import RapidOCR

# 페이지 기본 설정
st.set_page_config(page_title="선적 서류 자동 분류 및 교차 검증 AI", page_icon="📄", layout="wide")

# OCR 엔진 캐싱 (페이지 새로고침 시마다 모델 재로딩 방지)
@st.cache_resource
def get_ocr_engine():
    return RapidOCR()

ocr_engine = get_ocr_engine()

def run_ocr_with_rotation(page, target_rot):
    """페이지 회전 각도를 직접 적용한 뒤 OCR 실행"""
    page.set_rotation(target_rot % 360)
    pix = page.get_pixmap(dpi=200)
    result, _ = ocr_engine(pix.tobytes("png"))
    if not result:
        return ""
    return "\n".join([item[1] for item in result])

def classify_page(text):
    """6개 핵심 서류 판별 (나머지 제외)"""
    norm = re.sub(r"\s+", " ", text.upper())

    exclude_keywords = [
        "FIRST OF EXCHANGE",
        "SECOND OF EXCHANGE",
        "FINAL MANIFEST",
        "LOTS CAST DETAILS",
        "CAST LOT SUMMARY LIST",
    ]
    if any(k in norm for k in exclude_keywords):
        return None

    if any(k in norm for k in [
        "CERTIFICATE OF ANALYSIS",
        "CHEMICAL COMPOSITION",
        "MILL TEST",
        "ASTM E1251",
        "ISO/IEC 17025",
        "ACCREDITED LABORATORY",
    ]) or (all(el in norm for el in ["SILICON", "MANGANESE", "VANADIUM"])):
        return "COA"

    if any(k in norm for k in ["CERTIFICATE OF ORIGIN", "FREE TRADE AGREEMENT", "CHAMBER OF COMMERCE"]):
        return "COO"

    if any(k in norm for k in [
        "MARINE CERTIFICATE",
        "MARINE POLICY",
        "INSTITUTE CARGO CLAUSES",
        "CERTIFICATE OF INSURANCE",
        "THIS INSURANCE SHALL BE GOVERNED",
        "METALS AND MINERALS INSURANCE",
    ]):
        return "해상보험"

    if any(k in norm for k in ["BILL OF LADING", "CONGENBILL", "CONDITIONS OF CARRIAGE"]):
        return "BL"

    if any(k in norm for k in ["PACKING LIST", "WEIGHT LIST"]):
        return "PL"

    if "COMMERCIAL INVOICE" in norm:
        return "CI"

    return None

def extract_page_text_and_rotation(page):
    """텍스트 추출 + 가로 페이지 강제 세로 정방향 회전 각도 판별"""
    orig_rot = page.rotation
    is_landscape = page.rect.width > page.rect.height

    if is_landscape:
        best_text = ""
        best_rot = (orig_rot + 90) % 360
        best_score = -1

        for delta in (90, 270):
            cand_rot = (orig_rot + delta) % 360
            ocr_text = run_ocr_with_rotation(page, cand_rot)
            score = len(ocr_text) + (5000 if classify_page(ocr_text) is not None else 0)
            if score > best_score:
                best_score = score
                best_text = ocr_text
                best_rot = cand_rot

        page.set_rotation(orig_rot)
        return best_text, best_rot

    text = page.get_text("text").strip()
    if len(text) >= 40 and classify_page(text) is not None:
        return text, orig_rot

    ocr_text = run_ocr_with_rotation(page, orig_rot)
    if classify_page(ocr_text) is not None:
        return ocr_text, orig_rot

    best_text = ocr_text
    best_rot = orig_rot
    for delta in (90, 270):
        cand_rot = (orig_rot + delta) % 360
        rot_text = run_ocr_with_rotation(page, cand_rot)
        if classify_page(rot_text) is not None:
            page.set_rotation(orig_rot)
            return rot_text, cand_rot
        if len(rot_text) > len(best_text):
            best_text = rot_text
            best_rot = cand_rot

    page.set_rotation(orig_rot)
    return (text if len(text) >= len(best_text) else best_text), best_rot

def extract_bl_number(text):
    """파일명용 B/L 번호 추출"""
    norm = re.sub(r"\s+", " ", text.upper())
    patterns = [
        r"(?:B/?L\s*NO\.?|BILL\s*OF\s*LADING\s*NO\.?|B/?L\s*NUMBER)[\s:]*([A-Z0-9-]{6,25})",
        r"\b(RIO[A-Z0-9]{5,15})\b",
    ]
    for pat in patterns:
        match = re.search(pat, norm)
        if match:
            candidate = re.sub(r'[\\/:*?"<>|]', '', match.group(1).strip())
            if any(ch.isdigit() for ch in candidate):
                return candidate
    return None

def extract_check_fields(text):
    """교차 검증용 핵심 항목 추출"""
    norm = re.sub(r"\s+", " ", text.upper())
    fields = {}

    m = re.search(r"(\d[\d,]*)\s*BUNDLES?", norm)
    if m:
        fields["번들수량"] = m.group(1).replace(",", "")

    m = re.search(r"\(?(\d[\d,]*)\)?\s*PIECES?", norm)
    if m:
        fields["피스수량"] = m.group(1).replace(",", "")

    m = re.search(r"NET\s*WEIGHT[\s:]*([\d,.]+)\s*MT", norm) or re.search(r"([\d,.]+)\s*MT\s*(?:TOTAL\s*)?NET", norm)
    if m:
        fields["순중량(MT)"] = m.group(1).replace(",", "")

    m = re.search(r"GROSS\s*WEIGHT[\s:]*([\d,.]+)\s*MT", norm) or re.search(r"([\d,.]+)\s*MT\s*(?:TOTAL\s*)?GROSS", norm)
    if m:
        fields["총중량(MT)"] = m.group(1).replace(",", "")

    m = re.search(r"L/C\s*NO\.?[\s:]*([A-Z0-9-]{6,30})", norm)
    if m:
        fields["L/C번호"] = m.group(1).strip()

    return fields

def cross_check_documents(texts_by_type):
    """서류 간(CI, 해상보험, BL, PL, COO) 핵심 수치 교차 검증"""
    target_docs = ["CI", "해상보험", "BL", "PL", "COO"]
    extracted = {}

    for doc_type in target_docs:
        if doc_type in texts_by_type:
            extracted[doc_type] = extract_check_fields("\n".join(texts_by_type[doc_type]))

    check_keys = ["번들수량", "피스수량", "순중량(MT)", "총중량(MT)", "L/C번호"]
    mismatches = []
    check_rows = []

    for key in check_keys:
        found = {doc: vals[key] for doc, vals in extracted.items() if key in vals}
        if not found:
            continue
        unique_vals = set(found.values())
        is_match = len(unique_vals) == 1
        status = "✔ 일치" if is_match else "❗ 불일치"
        detail = ", ".join([f"{doc}: {v}" for doc, v in found.items()])
        check_rows.append({"검증 항목": key, "상태": status, "서류별 추출 값": detail})

        if not is_match:
            mismatches.append(f"**{key}** 불일치 → {' / '.join([f'{doc}={v}' for doc, v in found.items()])}")

    return check_rows, mismatches

def process_uploaded_pdf(uploaded_file):
    """업로드된 PDF 메모리 상에서 분석 및 분할"""
    file_bytes = uploaded_file.read()
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    total_pages = len(doc)

    pages_by_type = {}
    texts_by_type = {}
    page_logs = []
    detected_bl = None

    progress_bar = st.progress(0, text="페이지 OCR 및 문서 분류 진행 중...")

    for i, page in enumerate(doc):
        orig_rot = page.rotation
        text, final_rot = extract_page_text_and_rotation(page)
        doc_type = classify_page(text)

        if not detected_bl:
            detected_bl = extract_bl_number(text)

        rot_note = f"세로 정방향 회전 ({final_rot}°)" if final_rot != orig_rot else "유지"

        if doc_type:
            pages_by_type.setdefault(doc_type, []).append((i, final_rot))
            texts_by_type.setdefault(doc_type, []).append(text)
            page_logs.append({"페이지": f"{i + 1}p", "분류 결과": doc_type, "회전 보정": rot_note})
        else:
            page_logs.append({"페이지": f"{i + 1}p", "분류 결과": "제외 (불필요 서류)", "회전 보정": "-"})

        progress_bar.progress((i + 1) / total_pages, text=f"페이지 분석 중... ({i + 1}/{total_pages})")

    progress_bar.empty()

    if not pages_by_type:
        doc.close()
        return None

    check_rows, mismatches = cross_check_documents(texts_by_type)

    # 분할된 PDF 파일들을 메모리(ZIP)로 생성
    prefix = f"{detected_bl}_" if detected_bl else ""
    split_files = {}
    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for doc_type, page_items in pages_by_type.items():
            new_doc = fitz.open()
            for idx, final_rot in page_items:
                new_doc.insert_pdf(doc, from_page=idx, to_page=idx)
                new_doc[-1].set_rotation(final_rot)

            pdf_bytes = new_doc.tobytes()
            new_doc.close()

            out_name = f"{prefix}{doc_type}.pdf"
            split_files[out_name] = (pdf_bytes, len(page_items))
            zf.writestr(out_name, pdf_bytes)

    doc.close()
    zip_buffer.seek(0)

    return {
        "bl_number": detected_bl,
        "page_logs": page_logs,
        "check_rows": check_rows,
        "mismatches": mismatches,
        "split_files": split_files,
        "zip_bytes": zip_buffer.getvalue(),
        "zip_name": f"{prefix}분류서류.zip" if detected_bl else f"{uploaded_file.name.rsplit('.', 1)[0]}_분류서류.zip"
    }

# ==================== [웹 UI 화면 구성] ====================
st.title("📄 선적 서류 자동 분류 · 회전 보정 · 교차 검증 시스템")
st.markdown("통합 스캔된 선적 PDF를 업로드하면 **6대 핵심 서류(CI, PL, BL, COO, COA, 해상보험)**를 자동 분류하고 수량/중량/L/C 번호를 교차 검증합니다.")

with st.expander("ℹ️ 지원 기능 및 검증 항목 안내"):
    st.markdown("""
    - **자동 분류 대상:** `CI` (상업송장), `PL` (포장명세서), `BL` (선하증권), `COO` (원산지증명서), `COA` (성적서), `해상보험` (환어음·적하목록 등 불필요 서류 자동 제외)
    - **자동 회전 보정:** 가로로 누운 스캔본을 OCR로 판독해 세로 정방향(90°/270°)으로 자동 회전
    - **교차 검증 항목:** 번들 수량, 피스 수량, 순중량(MT), 총중량(MT), L/C 번호 불일치 자동 탐지
    """)

uploaded_files = st.file_uploader(
    "분석할 선적 서류 PDF 파일을 업로드하세요 (여러 개 동시 업로드 가능)",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    if st.button("🚀 서류 분석 및 교차 검증 실행", type="primary"):
        for uploaded_file in uploaded_files:
            st.divider()
            st.subheader(f"📁 파일명: `{uploaded_file.name}`")

            with st.spinner("OCR 판독 및 서류 분류 중입니다..."):
                result = process_uploaded_pdf(uploaded_file)

            if not result:
                st.warning("⚠ 추출할 6대 핵심 서류가 발견되지 않았습니다.")
                continue

            bl_text = result["bl_number"] or "미감지"
            st.info(f"**감지된 B/L 번호:** `{bl_text}`")

            # 1. 교차 검증 결과 표시 (기존 tkinter 경고 팝업 대체)
            st.markdown("#### 🔍 서류 간 핵심 수치 교차 검증 결과")
            if result["mismatches"]:
                st.error("🚨 **선적 서류 간 수치 불일치(하자)가 감지되었습니다!**\n\n" + "\n".join([f"- {m}" for m in result["mismatches"]]))
            else:
                st.success("✅ **모든 검증 항목이 서류 간 완벽히 일치합니다.**")

            if result["check_rows"]:
                st.dataframe(pd.DataFrame(result["check_rows"]), use_container_width=True, hide_index=True)

            # 2. 결과 파일 다운로드 및 페이지 상세 로그
            col1, col2 = st.columns([1, 1])

            with col1:
                st.markdown("#### 📥 분류 완료 파일 다운로드")
                st.download_button(
                    label=f"📦 전체 서류 일괄 다운로드 ({result['zip_name']})",
                    data=result["zip_bytes"],
                    file_name=result["zip_name"],
                    mime="application/zip",
                    type="primary",
                    key=f"zip_{uploaded_file.name}"
                )
                for fname, (fbytes, pcount) in result["split_files"].items():
                    st.download_button(
                        label=f"📄 {fname} ({pcount}장)",
                        data=fbytes,
                        file_name=fname,
                        mime="application/pdf",
                        key=f"pdf_{uploaded_file.name}_{fname}"
                    )

            with col2:
                st.markdown("#### 📑 페이지별 분류 및 회전 보정 내역")
                st.dataframe(pd.DataFrame(result["page_logs"]), use_container_width=True, hide_index=True)