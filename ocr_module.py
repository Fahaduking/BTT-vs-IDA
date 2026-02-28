import pytesseract
import re
import platform
import shutil
from PIL import Image

# --- SMART TESSERACT PATH DETECTION ---
if platform.system() == "Windows":
    # Your local Windows path
    pytesseract.pytesseract.tesseract_cmd = r'C:\Users\lenovo\OneDrive\Desktop\tesseract\tesseract.exe'
else:
    # Cloud/Linux path detection
    # This automatically finds where the Streamlit Linux server installed Tesseract
    tesseract_path = shutil.which('tesseract')
    if tesseract_path:
        pytesseract.pytesseract.tesseract_cmd = tesseract_path
    else:
        # Failsafe fallback
        pytesseract.pytesseract.tesseract_cmd = '/usr/bin/tesseract'

def extract_cbc_data(image_file):
    img = Image.open(image_file)
    extracted_text = pytesseract.image_to_string(img)
    
    extracted_values = {'WBC': 0.0, 'PLT': 0.0, 'Hb': 0.0, 'RBC': 0.0, 'HCT': 0.0, 'MCV': 0.0, 'MCH': 0.0, 'MCHC': 0.0, 'RDW': 0.0}

    patterns = {
        'WBC': r'(?i)(?:WBC|White\s*Blood|Leukocytes|TLC)[^\d]*(\d+(?:\.\d+)?)',
        'PLT': r'(?i)(?:PLT|Platelets?|Thrombocytes)[^\d]*(\d+(?:\.\d+)?)',
        'Hb': r'(?i)(?:Hb|HGB|Hemoglobin)[^\d]*(\d+(?:\.\d+)?)',
        'RBC': r'(?i)(?:RBC|Red\s*Blood|Erythrocytes)[^\d]*(\d+(?:\.\d+)?)',
        'HCT': r'(?i)(?:HCT|Hematocrit|PCV)[^\d]*(\d+(?:\.\d+)?)',
        'MCV': r'(?i)(?:MCV|Mean\s*Cell\s*Volume)[^\d]*(\d+(?:\.\d+)?)',
        'MCHC': r'(?i)(?:MCHC|Mean\s*Cell\s*Hemoglobin\s*Concentration)[^\d]*(\d+(?:\.\d+)?)',
        'MCH': r'(?i)(?:MCH\b|Mean\s*Cell\s*Hemoglobin\b)[^\d]*(\d+(?:\.\d+)?)',
        'RDW': r'(?i)(?:RDW|RDW-CV|Red\s*Cell\s*Distribution)[^\d]*(\d+(?:\.\d+)?)'
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, extracted_text)
        if match:
            val = float(match.group(1))
            if key == 'RBC' and val > 10: val = val / 100.0 if val > 100 else val / 10.0
            if key == 'Hb' and val > 30: val = val / 10.0
            if key == 'HCT' and val < 1.0: val = val * 100.0
            extracted_values[key] = val
                
    return extracted_values, extracted_text