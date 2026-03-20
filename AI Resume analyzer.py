import PyPDF2
import nltk
import re
from nltk.corpus import stopwords

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
def extract_text(file):
    pdf = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf.pages:
        text += page.extract_text()
    return text


def clean_text(text):
    text = re.sub(r'\W', ' ', text)
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)
skills_list = ["python","machine learning","data analysis","sql","deep learning"]

def extract_skills(text):
    found = []
    for skill in skills_list:
        if skill in text:
            found.append(skill)
    return found
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def match_score(resume, job_desc):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume, job_desc])
    score = cosine_similarity(vectors[0], vectors[1])
    return score[0][0]
def smart_match(resume, job_desc):
    resume_words = set(resume.split())
    jd_words = set(job_desc.split())
    
    common = resume_words.intersection(jd_words)
    score = len(common) / len(jd_words)
    
    return score
import streamlit as st

st.title("AI Resume Analyzer")

uploaded_file = st.file_uploader("Upload Resume", type="pdf")

job_desc = st.text_area("Paste Job Description")

if uploaded_file:
    text = extract_text(uploaded_file)
    clean = clean_text(text)
    
    skills = extract_skills(clean)
    
    job_desc_clean = clean_text(job_desc)
    score = smart_match(clean, job_desc_clean)
    st.write("Resume Text:", clean[:200])
    st.write("JD Text:", job_desc_clean[:200])
    st.write("Skills Found:", skills)
    st.write("Match Score:", round(score*100,2), "%")



    
