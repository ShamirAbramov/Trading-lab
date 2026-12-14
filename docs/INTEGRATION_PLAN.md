# תוכנית שילוב ומטריצת בדיקות: strategy-lab, ai-brain, knowledge-replay

> מסמך תכנון בלבד. שום דבר כאן לא ממוזג. כל מיזוג ל-`main` דורש אישור של שמיר, ורק אחרי סגירת ניו יורק ותל אביב.
> נכתב 14.12.2026 (21:00 UTC בערך), ענף `ai/integration-plan`. ערוץ: Trading-lab-collab#1.

## מצב הענפים (SHA נבדקו ב-14.12 ~20:00 UTC)

| ענף | ראש | בסיס מול main | לפני / אחרי main |
|----|-----|---------------|-------------------|
| main | 533c67a | | |
| feat/strategy-lab | 55a713c | 8547c22 | +13 / -3 |
| feat/ai-brain | 1449107 | 04c5e93 | +6 / -19 |
| feat/knowledge-replay | 6c402bc | c570ae4 | +26 / -8 |

## מיזוג ניסיון (מקומי בלבד, לא נדחף)

סדר: main ← strategy-lab ← ai-brain ← knowledge-replay.
- **קונפליקטים בטקסט:** אין.
- **בדיקות אחרי שלושת המיזוגים:** `python -m unittest discover -s tests`: 375 בדיקות, כולן עברו, 441 שניות, Python 3.13.
- **העתק כפול של strategylab:** `feat/knowledge-replay` מכיל העתק ישן יותר של `tradinglab/strategylab/*`, `tests/test_strategylab.py` (309 שורות מול 399) ו-`experiments/strategylab_*.py`. במיזוג בסדר הזה git בחר בגרסה של strategy-lab, והבדיקות של replay עברו עליה. אם ממזגים בסדר אחר, הגרסה הישנה עלולה לחזור. **לכן: strategy-lab ממוזג ראשון, ו-replay מתיישר עליו לפני המיזוג שלו.**

## קבצים משותפים (כאן קורות התנגשויות שקטות)

| קובץ | מי משנה | מה | סיכון |
|------|---------|----|-------|
| `tradinglab/__main__.py` | strategy-lab, ai-brain, replay | פעולה `strategy-track`, פקודות `brain` | נמוך, בדיקות עוברות |
| `tradinglab/cloud.py` | strategy-lab, replay | `strategy_track()` ושמירת תוצאות | בינוני: רץ בלולאה החיה |
| `tradinglab/agents.py` | ai-brain | ווים של brain (רישום בלבד, בתוך try/except) | בינוני: רץ בלולאה החיה |
| `tradinglab/ui/static/app.html` | strategy-lab, replay (אותה גרסה) | לשונית אסטרטגיות | נמוך |
| `.github/scripts/live.sh`, `.github/workflows/live.yml` | strategy-lab | `strategy-track` אחרי הסגירה, `pip install numpy` | **גבוה: שינוי בלולאה החיה ותלות חיצונית ראשונה בה. רק באישור שמיר.** |

## מטריצת בדיקות רגרסיה

| # | נושא | ענף | בדיקה קיימת? | מה חסר |
|---|------|-----|--------------|--------|
| R1 | הצלבת מידע לפי יום ולא לפי שעת איתות ב-`agents.py` (ממצא ChatGPT) | main + ai-brain | כותרות חדשות כבר מסוננות לפי `signal_time`. radar, תחזיות, breadth ודיווחים לא | fixture: איתות 14:35, עדכונים 14:45, ביקורת 15:00. לשנות רשומות מאוחרות ולוודא שהעובדות לא משתנות |
| R2 | `ai_vs_rules` משווה מאושרים מול נדחים ולא תיק מול תיק (ממצא ChatGPT) | ai-brain | `test_ai_vs_rules_same_signals` (אותם איתותים, לא זוגי) | תשואה יומית זוגית של מדיניות AI מול כללים, כולל הימנעות, אותו הון ועלויות, בלוקים |
| R3 | `decide_for` קורא את `brain.json` האחרון בלי `as_of` (ממצא ChatGPT) | ai-brain | `test_evaluate_as_of_ignores_later_results` (רק ל-evaluate) | להקפיא איתות T, להוסיף תוצאות אחרי T, לרענן, להריץ שוב את T: המשקלות לא משתנים |
| R4 | זהות מקרה לפי סדר ב-`ingest.py` (ממצא ChatGPT) | ai-brain | `test_ingest_all_sources_once` (בלי השלמה מאוחרת) | לקלוט A, אחר כך [B,A], אחר כך [A]: מזהים קבועים ובלי הצמדת תוצאה לאיתות הלא נכון |
| R5 | שינוי ברים עתידיים לא משנה החלטות | replay | `test_future_noise_changes_nothing`, `test_leaky_strategy_is_caught` | לבעלים של replay: גם השהיית מילוי ותקופת paper עתידית |
| R6 | מינימום בלוקים לציון positive (#4) | ai/issue-4-evidence-audit | `tests/test_evidence_audit.py` (6) | ממתין לביקורת ChatGPT ולאישור שמיר |
| R7 | הלולאה החיה אחרי המיזוג | כל הענפים | אין | הרצה יבשה של `live.sh` על כל ה-acts בסביבת בדיקה, בלי סודות, לפני מיזוג |

## סדר מיזוג מוצע (כל שלב: אישור שמיר, אחרי הסגירה, כל הבדיקות, ואז השלב הבא)

1. `docs/ai-collab`: מסמכים בלבד (כבר אושר להלילה).
2. `feat/strategy-lab`: כולל השינוי ב-`live.yml` (numpy). צריך החלטה נפרדת של שמיר על התלות.
3. `feat/ai-brain`: רק אחרי R1-R4, או עם ה-hooks כבויים עד שיעברו.
4. `feat/knowledge-replay`: אחרי התיישרות על strategy-lab (העתק כפול).
5. `ai/issue-4-evidence-audit`: אחרי ביקורת ChatGPT.

## מה התוכנית לא בדקה
- לא הרצתי את הלולאה החיה (`live.sh`) על העץ הממוזג.
- לא מדדתי זמני ריצה של `strategy-track` ב-Actions.
- R1-R4 הם ממצאים סטטיים של ChatGPT. עוד לא נכתבה בדיקה שמראה אותם בפועל.
