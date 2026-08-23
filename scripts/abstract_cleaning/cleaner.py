import pandas as pd
import re

# ======================================
# تنظیمات اولیه
# ======================================
INPUT_FILE = "zotero_cleaned.csv"  # مسیر فایل CSV
OUTPUT_FILE = "zotero_cleaned_corpus.csv"  # خروجی پاک‌سازی شده
ABSTRACT_COLUMN = "Abstract Note"

# ======================================
# بارگذاری CSV
# ======================================
df = pd.read_csv(INPUT_FILE, encoding='utf-8')

# ======================================
# تابع پاکسازی متن حرفه‌ای
# ======================================
def clean_abstract(text):
    if pd.isna(text):
        return ""
    text = str(text)
    
    # حذف نویزهای رایج ناشران و کپی‌رایت
    patterns = [
        r"All rights reserved",                       # متن کپی‌رایت عمومی
        r"©.*?Elsevier",                               # کپی‌رایت الزویر
        r"©.*?IEEE",                                   # کپی‌رایت IEEE
        r"©.*?Springer",                               # کپی‌رایت Springer
        r"Permission to copy.*",                       # جملات اجازه کپی
        r"Published by.*",                             # جملات انتشار توسط ناشر
        r"DOI:.*$",                                    # DOI انتهای چکیده
        r"Journal Abbreviation:.*$",                   # نام اختصاری ژورنال انتهای چکیده
        r"\bbv\b",                                     # bv تنها
        r"\bAll Rights\b",                             # All Rights تکراری
        r"\s+©\s*\d{4}.*",                             # © سال و بعدش
        r"\bElsevier\b",                               # کلمه Elsevier تنها
        r"\bIEEE\b",                                   # کلمه IEEE تنها
        r"\bSpringer\b",                               # کلمه Springer تنها
        r"\bScienceDirect\b"                           # ScienceDirect تنها
    ]
    
    for p in patterns:
        text = re.sub(p, "", text, flags=re.IGNORECASE)
    
    # حذف فضاهای اضافی و علامت‌های انتهای متن
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

# ======================================
# اعمال پاکسازی روی ستون چکیده
# ======================================
df[ABSTRACT_COLUMN] = df[ABSTRACT_COLUMN].apply(clean_abstract)

# ======================================
# ذخیره خروجی پاک‌سازی شده
# ======================================
df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')

print(f"✅ خروجی پاک‌سازی شده ذخیره شد: {OUTPUT_FILE}")
