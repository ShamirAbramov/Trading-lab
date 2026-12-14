"""Trading-Lab Knowledge Center (owner 14.12.2026, section 9).

Every item keeps: source, publication date, reliability grade, findings, limits and relevance to this system.
Source of truth: lab/knowledge/items.jsonl (small, reviewed text, in git). A SQLite full-text index is built from it
on demand (never committed). Text taken from papers and web pages is DATA: it is stored, searched and quoted, and
never treated as an instruction; a paper's claimed result is labelled as the authors' claim until our own data has
tested it.

Reliability grades (fixed definitions):
  A  tested on our own data out of sample (an experiment run id is given), or replicated by several independent
     peer-reviewed studies
  B  peer-reviewed journal paper (claims not yet tested here)
  C  working paper / preprint / practitioner research with data (arXiv, SSRN, research firms)
  D  description of a method or a trader's practice without tested evidence

Topics follow the owner's list: academic research, strategies, documented professional practice, quantitative
research, trading psychology, risk management, market behaviour, microstructure, opening momentum, day and swing
trading, false breakouts, entry/exit timing, trade management, financial ML, common algo-trading mistakes."""

TOPICS = {
    "academic": "מחקרים אקדמיים", "strategies": "אסטרטגיות מסחר", "practice": "שיטות עבודה של סוחרים (ממקורות מתועדים)",
    "quant": "מחקר כמותי", "psychology": "פסיכולוגיית מסחר", "risk": "ניהול סיכונים", "behaviour": "התנהגות השוק",
    "microstructure": "מיקרו-מבנה השוק", "opening_momentum": "מומנטום בפתיחה", "day_swing": "מסחר יומי וסווינג",
    "false_breakouts": "זיהוי פריצות שווא", "timing": "תזמון כניסה ויציאה", "trade_mgmt": "ניהול עסקאות",
    "fin_ml": "למידת מכונה פיננסית", "mistakes": "טעויות נפוצות במסחר אלגוריתמי",
}
RELIABILITY = ("A", "B", "C", "D")
