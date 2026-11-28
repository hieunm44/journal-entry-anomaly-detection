"""BƯỚC 9.7 — Xuất báo cáo Excel có tô màu (fallback CSV nếu thiếu openpyxl)."""
from __future__ import annotations

import os

import pandas as pd

from sampling import OUTPUT_COLS

COL_RENAME = {
    "recorded_date": "Ngày Ghi Sổ", "voucher_date": "Ngày CT",
    "voucher_no": "Số CT", "dr_tk": "TK Nợ",
    "cr_tk": "TK Có", "dr_cr_pair": "Cặp DR→CR",
    "amount_vnd": "Số Tiền (VND)", "partner_code": "Mã Đối Tác",
    "partner_name": "Tên Đối Tác", "description": "Diễn Giải",
    "has_fx": "Ngoại Tệ", "is_negative": "Bút Toán Âm",
    "posting_lag": "Trễ HT (ngày)", "votes": "Số Phiếu (/4)",
    "consensus_score": "Điểm Consensus", "AP": "AP Score",
    "RE": "RE Score", "AS": "AS Score",
    "anomaly_type": "Loại BT", "reason": "Lý Do (SHAP)",
    "sample_layer": "Lớp Chọn Mẫu",
}

COL_WIDTH = {
    "Ngày Ghi Sổ": 12, "Ngày CT": 10, "Số CT": 12, "TK Nợ": 8, "TK Có": 8,
    "Cặp DR→CR": 12, "Số Tiền (VND)": 18, "Mã Đối Tác": 12, "Tên Đối Tác": 22,
    "Diễn Giải": 30, "Ngoại Tệ": 9, "Bút Toán Âm": 12, "Trễ HT (ngày)": 13,
    "Số Phiếu (/4)": 12, "Điểm Consensus": 15, "AP Score": 10, "RE Score": 10,
    "AS Score": 10, "Loại BT": 10, "Lý Do (SHAP)": 55, "Lớp Chọn Mẫu": 15,
}


def export_report(output: pd.DataFrame, review_list: pd.DataFrame, out_dir: str, filename: str) -> str:
    """Ghi 2 sheet: Top_Anomaly (mẫu kiểm toán, tô màu) và All_Scored (toàn bộ). Trả đường dẫn file."""
    os.makedirs(out_dir, exist_ok=True)
    review_cols = OUTPUT_COLS + ["sample_layer"]
    try:
        import openpyxl
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError:
        out_csv = os.path.join(out_dir, os.path.splitext(filename)[0] + ".csv")
        review_list[review_cols].to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"openpyxl chưa cài. Xuất CSV: {out_csv}")
        return out_csv

    outpath = os.path.join(out_dir, filename)
    top_df = review_list[review_cols].rename(columns=COL_RENAME)
    all_df = output[OUTPUT_COLS].rename(columns=COL_RENAME)

    wb = openpyxl.Workbook()
    ws1 = wb.active; ws1.title = "Top_Anomaly"
    ws2 = wb.create_sheet("All_Scored")

    def write_sheet(ws, df, color_rows=False):
        FILL = {
            "global_hi": PatternFill("solid", fgColor="C00000"),
            "local_hi": PatternFill("solid", fgColor="FF6600"),
            "med": PatternFill("solid", fgColor="FFD966"),
            "low": PatternFill("solid", fgColor="F2F2F2"),
            "neg": PatternFill("solid", fgColor="FFCCCC"),
        }
        for ci, cn in enumerate(df.columns, 1):
            c = ws.cell(row=1, column=ci, value=cn)
            c.font = Font(bold=True, color="FFFFFF", size=10)
            c.fill = PatternFill("solid", fgColor="1F4E79")
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.freeze_panes = "A2"
        ws.row_dimensions[1].height = 28

        for ri, (_, row_data) in enumerate(df.iterrows(), 2):
            votes_v = row_data.get("Số Phiếu (/4)", 0) or 0
            type_v = str(row_data.get("Loại BT", ""))
            neg_v = row_data.get("Bút Toán Âm", 0) or 0
            if color_rows:
                if neg_v:                                 fill, fc = FILL["neg"], "000000"
                elif votes_v >= 3 and type_v == "GLOBAL": fill, fc = FILL["global_hi"], "FFFFFF"
                elif votes_v >= 3 and type_v == "LOCAL":  fill, fc = FILL["local_hi"], "FFFFFF"
                elif votes_v == 2:                        fill, fc = FILL["med"], "000000"
                else:                                     fill, fc = FILL["low"], "000000"
            else:
                fill, fc = None, "000000"
            for ci, val in enumerate(row_data, 1):
                cell = ws.cell(row=ri, column=ci, value=val)
                cell.font = Font(size=9, color=fc)
                cell.alignment = Alignment(vertical="center")
                if fill:
                    cell.fill = fill

        for ci, cn in enumerate(df.columns, 1):
            ws.column_dimensions[get_column_letter(ci)].width = COL_WIDTH.get(cn, 14)

    write_sheet(ws1, top_df, color_rows=True)
    write_sheet(ws2, all_df, color_rows=False)

    lr = len(top_df) + 3
    ws1.cell(row=lr, column=1, value="Chú thích:").font = Font(bold=True)
    for i, (txt, bg, fg) in enumerate([
        ("Đỏ đậm  = GLOBAL ≥3/4 phiếu — ưu tiên cao nhất", "C00000", "FFFFFF"),
        ("Cam     = LOCAL ≥3/4 phiếu  — tổ hợp lạ", "FF6600", "FFFFFF"),
        ("Vàng    = 2/4 phiếu", "FFD966", "000000"),
        ("Hồng    = Bút toán âm (đảo chiều)", "FFCCCC", "000000"),
    ], 1):
        c = ws1.cell(row=lr + i, column=1, value=txt)
        c.fill = PatternFill("solid", fgColor=bg)
        c.font = Font(color=fg, bold=True)

    wb.save(outpath)
    print(f"✓ Đã xuất: {os.path.abspath(outpath)}")
    print(f"  Sheet 'Top_Anomaly': {len(top_df)} bút toán | Sheet 'All_Scored': {len(all_df):,} bút toán")
    return outpath
