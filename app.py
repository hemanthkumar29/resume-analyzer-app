"""
AI-Powered Resume Analyzer Web Application
==========================================
A comprehensive tool for analyzing resumes against job descriptions using NLP and ML techniques.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import json
import re
import io
import base64
from typing import Dict, List, Tuple, Optional

# Document processing
import PyPDF2
from pdfminer.high_level import extract_text as pdfminer_extract_text
from docx import Document

# NLP and ML
import spacy
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# Download required NLTK data
import ssl
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# PDF Generation for reports
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# Initialize session state
if 'analyzed_resumes' not in st.session_state:
    st.session_state.analyzed_resumes = []

# Load NLP models
@st.cache_resource
def load_nlp_models():
    """Load and cache NLP models for better performance"""
    try:
        nlp = spacy.load("en_core_web_sm")
    except:
        import subprocess
        subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
        nlp = spacy.load('en_core_web_sm')
    
    # Load sentence transformer for semantic similarity
    sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    return nlp, sentence_model

class ResumeParser:
    """Class to handle resume parsing and extraction"""
    
    def __init__(self, nlp_model):
        self.nlp = nlp_model
        self.skills_database = self._load_skills_database()
    
    def _load_skills_database(self) -> List[str]:
        """Load a comprehensive list of technical and soft skills"""
        technical_skills = [
            'python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'php', 'swift', 'kotlin',
            'sql', 'nosql', 'mongodb', 'postgresql', 'mysql', 'oracle', 'redis',
            'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'git', 'ci/cd',
            'react', 'angular', 'vue', 'node.js', 'django', 'flask', 'spring', 'express',
            'machine learning', 'deep learning', 'nlp', 'computer vision', 'tensorflow',
            'pytorch', 'scikit-learn', 'pandas', 'numpy', 'data analysis', 'data science',
            'html', 'css', 'rest api', 'graphql', 'microservices', 'agile', 'scrum',
            'linux', 'windows', 'macos', 'bash', 'powershell', 'networking', 'security'
        ]
        
        soft_skills = [
            'leadership', 'communication', 'teamwork', 'problem solving', 'critical thinking',
            'creativity', 'adaptability', 'time management', 'project management',
            'analytical', 'detail oriented', 'strategic thinking', 'collaboration'
        ]
        
        return technical_skills + soft_skills
    
    def extract_text_from_pdf(self, file) -> str:
        """Extract text from PDF file using multiple methods for better accuracy"""
        text = ""
        
        # Method 1: Try PyPDF2
        try:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        except:
            pass
        
        # Method 2: If PyPDF2 fails or gives poor results, try pdfminer
        if len(text.strip()) < 100:
            try:
                file.seek(0)
                text = pdfminer_extract_text(file)
            except:
                pass
        
        return text
    
    def extract_text_from_docx(self, file) -> str:
        """Extract text from DOCX file"""
        doc = Document(file)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        
        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text += cell.text + " "
            text += "\n"
        
        return text
    
    def extract_email(self, text: str) -> Optional[str]:
        """Extract email address from text"""
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        return emails[0] if emails else None
    
    def extract_phone(self, text: str) -> Optional[str]:
        """Extract phone number from text"""
        phone_patterns = [
            r'[\+]?[(]?[0-9]{1,3}[)]?[-\s\.]?[(]?[0-9]{1,4}[)]?[-\s\.]?[0-9]{1,4}[-\s\.]?[0-9]{1,9}',
            r'\d{3}[-\.\s]??\d{3}[-\.\s]??\d{4}',
            r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        ]
        
        for pattern in phone_patterns:
            phones = re.findall(pattern, text)
            if phones:
                return phones[0]
        return None
    
    def extract_skills(self, text: str) -> List[str]:
        """Extract skills from resume text"""
        text_lower = text.lower()
        found_skills = []
        
        # Check for exact matches
        for skill in self.skills_database:
            if skill.lower() in text_lower:
                found_skills.append(skill)
        
        # Use NLP to find additional skills
        doc = self.nlp(text)
        
        # Extract technical terms and proper nouns that might be skills
        for ent in doc.ents:
            if ent.label_ in ["ORG", "PRODUCT", "GPE"] and len(ent.text) > 2:
                if any(tech_word in ent.text.lower() for tech_word in ['framework', 'library', 'tool', 'platform']):
                    found_skills.append(ent.text)
        
        # Remove duplicates and return
        return list(set(found_skills))
    
    def extract_education(self, text: str) -> List[Dict]:
        """Extract education information"""
        education = []
        
        # Common degree patterns
        degree_patterns = [
            r'(?i)(bachelor|b\.?s\.?|b\.?a\.?|master|m\.?s\.?|m\.?a\.?|ph\.?d\.?|mba|associate)',
            r'(?i)(computer science|engineering|business|mathematics|physics|chemistry|biology)'
        ]
        
        # Find education sections
        education_keywords = ['education', 'academic', 'qualification', 'degree']
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            if any(keyword in line.lower() for keyword in education_keywords):
                # Look at the next few lines for education details
                for j in range(i, min(i+5, len(lines))):
                    for pattern in degree_patterns:
                        if re.search(pattern, lines[j]):
                            education.append({
                                'text': lines[j].strip(),
                                'line_number': j
                            })
        
        return education
    
    def extract_experience(self, text: str) -> List[Dict]:
        """Extract work experience"""
        experience = []
        
        # Pattern for years of experience
        year_pattern = r'\b(19|20)\d{2}\b'
        
        # Keywords indicating experience section
        exp_keywords = ['experience', 'employment', 'work history', 'professional']
        
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            if any(keyword in line.lower() for keyword in exp_keywords):
                # Extract the next several lines as experience
                for j in range(i+1, min(i+10, len(lines))):
                    if lines[j].strip():
                        # Check if line contains years
                        years = re.findall(year_pattern, lines[j])
                        if years or any(role in lines[j].lower() for role in ['developer', 'engineer', 'manager', 'analyst', 'designer']):
                            experience.append({
                                'text': lines[j].strip(),
                                'years': years
                            })
        
        return experience
    
    def calculate_experience_years(self, experience: List[Dict]) -> int:
        """Calculate total years of experience"""
        years = []
        for exp in experience:
            if exp.get('years'):
                years.extend([int(y) for y in exp['years']])
        
        if len(years) >= 2:
            return max(years) - min(years)
        return 0
    
    def parse_resume(self, text: str) -> Dict:
        """Main method to parse resume and extract all information"""
        return {
            'email': self.extract_email(text),
            'phone': self.extract_phone(text),
            'skills': self.extract_skills(text),
            'education': self.extract_education(text),
            'experience': self.extract_experience(text),
            'experience_years': self.calculate_experience_years(self.extract_experience(text)),
            'raw_text': text[:1000]  # Store first 1000 chars for reference
        }

class JobDescriptionAnalyzer:
    """Class to analyze job descriptions and extract requirements"""
    
    def __init__(self, nlp_model):
        self.nlp = nlp_model
    
    def extract_required_skills(self, text: str) -> List[str]:
        """Extract required skills from job description"""
        skills = []
        
        # Common skill indicators in job descriptions
        skill_indicators = [
            'required', 'must have', 'should have', 'experience with',
            'knowledge of', 'proficient in', 'familiar with', 'expertise in'
        ]
        
        lines = text.split('\n')
        for line in lines:
            line_lower = line.lower()
            if any(indicator in line_lower for indicator in skill_indicators):
                # Extract potential skills from this line
                doc = self.nlp(line)
                for token in doc:
                    if token.pos_ in ['NOUN', 'PROPN'] and len(token.text) > 2:
                        skills.append(token.text)
        
        # Also extract from common technical terms
        technical_terms = re.findall(r'\b[A-Z][a-zA-Z]+\b', text)
        skills.extend([term for term in technical_terms if len(term) > 2])
        
        return list(set(skills))
    
    def extract_experience_requirement(self, text: str) -> int:
        """Extract required years of experience"""
        patterns = [
            r'(\d+)\+?\s*years?\s*(?:of\s*)?experience',
            r'(\d+)\+?\s*years?\s*(?:of\s*)?professional',
            r'minimum\s*(\d+)\s*years?'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text.lower())
            if match:
                return int(match.group(1))
        
        return 0
    
    def extract_education_requirement(self, text: str) -> List[str]:
        """Extract education requirements"""
        education = []
        
        degree_keywords = [
            'bachelor', 'master', 'phd', 'doctorate', 'associate',
            'b.s.', 'b.a.', 'm.s.', 'm.a.', 'mba'
        ]
        
        text_lower = text.lower()
        for keyword in degree_keywords:
            if keyword in text_lower:
                education.append(keyword)
        
        return education
    
    def analyze_job_description(self, text: str) -> Dict:
        """Main method to analyze job description"""
        return {
            'required_skills': self.extract_required_skills(text),
            'experience_years': self.extract_experience_requirement(text),
            'education': self.extract_education_requirement(text),
            'raw_text': text[:1000]
        }

class ResumeJobMatcher:
    """Class to match resumes with job descriptions"""
    
    def __init__(self, sentence_model):
        self.sentence_model = sentence_model
        self.tfidf_vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
    
    def calculate_skill_match(self, resume_skills: List[str], job_skills: List[str]) -> Tuple[float, List[str], List[str]]:
        """Calculate skill matching score and identify gaps"""
        if not job_skills:
            return 100.0, [], []
        
        resume_skills_lower = [s.lower() for s in resume_skills]
        job_skills_lower = [s.lower() for s in job_skills]
        
        matched_skills = []
        missing_skills = []
        
        for skill in job_skills_lower:
            if skill in resume_skills_lower:
                matched_skills.append(skill)
            else:
                # Check for partial matches
                partial_match = any(skill in rs or rs in skill for rs in resume_skills_lower)
                if partial_match:
                    matched_skills.append(skill)
                else:
                    missing_skills.append(skill)
        
        match_score = (len(matched_skills) / len(job_skills_lower)) * 100 if job_skills_lower else 0
        
        return match_score, matched_skills, missing_skills
    
    def calculate_semantic_similarity(self, resume_text: str, job_text: str) -> float:
        """Calculate semantic similarity using sentence transformers"""
        # Encode texts
        resume_embedding = self.sentence_model.encode([resume_text])
        job_embedding = self.sentence_model.encode([job_text])
        
        # Calculate cosine similarity
        similarity = cosine_similarity(resume_embedding, job_embedding)[0][0]
        
        return similarity * 100
    
    def calculate_tfidf_similarity(self, resume_text: str, job_text: str) -> float:
        """Calculate TF-IDF based similarity"""
        try:
            # Fit and transform texts
            tfidf_matrix = self.tfidf_vectorizer.fit_transform([resume_text, job_text])
            
            # Calculate cosine similarity
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            return similarity * 100
        except:
            return 0
    
    def calculate_experience_match(self, resume_years: int, required_years: int) -> float:
        """Calculate experience matching score"""
        if required_years == 0:
            return 100
        
        if resume_years >= required_years:
            return 100
        else:
            return (resume_years / required_years) * 100
    
    def generate_suggestions(self, missing_skills: List[str], experience_gap: int, score: float) -> List[str]:
        """Generate improvement suggestions"""
        suggestions = []
        
        if missing_skills:
            suggestions.append(f"Consider adding these skills to your resume if you have them: {', '.join(missing_skills[:5])}")
        
        if experience_gap > 0:
            suggestions.append(f"The role requires {experience_gap} more years of experience. Consider highlighting relevant projects or internships.")
        
        if score < 50:
            suggestions.append("Your resume needs significant improvements to match this role. Consider:")
            suggestions.append("- Tailoring your resume to include more relevant keywords from the job description")
            suggestions.append("- Highlighting achievements that align with the job requirements")
            suggestions.append("- Reformatting your resume to better emphasize relevant experience")
        elif score < 70:
            suggestions.append("Your resume is a moderate match. To improve:")
            suggestions.append("- Add more specific examples of relevant work")
            suggestions.append("- Quantify your achievements where possible")
            suggestions.append("- Ensure all relevant skills are clearly listed")
        elif score < 85:
            suggestions.append("Your resume is a good match! To make it excellent:")
            suggestions.append("- Fine-tune the language to mirror the job description")
            suggestions.append("- Add any missing technical skills you possess")
        else:
            suggestions.append("Excellent match! Your resume aligns well with the job requirements.")
            suggestions.append("Consider adding specific examples that demonstrate the required skills.")
        
        return suggestions
    
    def match_resume_to_job(self, resume_data: Dict, job_data: Dict, resume_text: str, job_text: str) -> Dict:
        """Main method to match resume with job description"""
        
        # Calculate different similarity scores
        skill_score, matched_skills, missing_skills = self.calculate_skill_match(
            resume_data.get('skills', []),
            job_data.get('required_skills', [])
        )
        
        semantic_score = self.calculate_semantic_similarity(resume_text, job_text)
        tfidf_score = self.calculate_tfidf_similarity(resume_text, job_text)
        
        experience_score = self.calculate_experience_match(
            resume_data.get('experience_years', 0),
            job_data.get('experience_years', 0)
        )
        
        # Calculate weighted overall score
        overall_score = (
            skill_score * 0.35 +
            semantic_score * 0.25 +
            tfidf_score * 0.15 +
            experience_score * 0.25
        )
        
        # Calculate experience gap
        experience_gap = max(0, job_data.get('experience_years', 0) - resume_data.get('experience_years', 0))
        
        # Generate suggestions
        suggestions = self.generate_suggestions(missing_skills, experience_gap, overall_score)
        
        return {
            'overall_score': round(overall_score, 2),
            'skill_score': round(skill_score, 2),
            'semantic_score': round(semantic_score, 2),
            'tfidf_score': round(tfidf_score, 2),
            'experience_score': round(experience_score, 2),
            'matched_skills': matched_skills,
            'missing_skills': missing_skills,
            'experience_gap': experience_gap,
            'suggestions': suggestions
        }

class ATSChecker:
    """Class to check ATS compatibility"""
    
    @staticmethod
    def check_ats_compatibility(text: str, file_type: str) -> Dict:
        """Check resume for ATS compatibility issues"""
        issues = []
        warnings = []
        score = 100
        
        # Check for common ATS issues
        
        # 1. Check for tables (tables can confuse ATS)
        if 'table' in text.lower() or '|' in text:
            warnings.append("Your resume might contain tables. Consider using simple formatting.")
            score -= 5
        
        # 2. Check for special characters
        special_chars = ['♦', '●', '▪', '➤', '✓', '◆']
        if any(char in text for char in special_chars):
            warnings.append("Special characters detected. Use simple bullets (• or -) instead.")
            score -= 5
        
        # 3. Check for headers/footers (in page info)
        if file_type == 'pdf' and ('page' in text.lower()[:50] or 'page' in text.lower()[-50:]):
            warnings.append("Headers/footers detected. Keep important info in main body.")
            score -= 3
        
        # 4. Check for standard sections
        standard_sections = ['experience', 'education', 'skills', 'summary', 'objective']
        found_sections = sum(1 for section in standard_sections if section in text.lower())
        if found_sections < 3:
            issues.append("Missing standard resume sections (Experience, Education, Skills).")
            score -= 10
        
        # 5. Check for contact information
        if '@' not in text:
            issues.append("No email address found. Ensure contact information is clearly visible.")
            score -= 10
        
        # 6. Check for excessive formatting (too many uppercase words might indicate issues)
        uppercase_words = re.findall(r'\b[A-Z]{2,}\b', text)
        if len(uppercase_words) > 20:
            warnings.append("Excessive use of uppercase text detected. Use normal case for better ATS parsing.")
            score -= 5
        
        # 7. Check minimum length
        if len(text) < 300:
            issues.append("Resume seems too short. Add more relevant content.")
            score -= 15
        
        return {
            'score': max(0, score),
            'issues': issues,
            'warnings': warnings,
            'is_ats_friendly': score >= 70
        }

class ReportGenerator:
    """Class to generate PDF reports"""
    
    @staticmethod
    def generate_pdf_report(analysis_results: Dict, filename: str = "resume_analysis_report.pdf") -> bytes:
        """Generate a PDF report of the analysis"""
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        story = []
        styles = getSampleStyleSheet()
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Title'],
            fontSize=24,
            textColor=colors.HexColor('#1f4788'),
            alignment=TA_CENTER
        )
        story.append(Paragraph("Resume Analysis Report", title_style))
        story.append(Spacer(1, 30))
        
        # Date
        story.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles['Normal']))
        story.append(Spacer(1, 20))
        
        # Overall Score Section
        score_style = ParagraphStyle(
            'ScoreStyle',
            parent=styles['Heading1'],
            fontSize=18,
            textColor=colors.HexColor('#2ecc71') if analysis_results['overall_score'] >= 70 else colors.HexColor('#e74c3c')
        )
        story.append(Paragraph(f"Overall Fit Score: {analysis_results['overall_score']}%", score_style))
        story.append(Spacer(1, 20))
        
        # Score Breakdown Table
        score_data = [
            ['Metric', 'Score'],
            ['Skill Match', f"{analysis_results['skill_score']}%"],
            ['Semantic Similarity', f"{analysis_results['semantic_score']}%"],
            ['Keyword Match (TF-IDF)', f"{analysis_results['tfidf_score']}%"],
            ['Experience Match', f"{analysis_results['experience_score']}%"]
        ]
        
        score_table = Table(score_data, colWidths=[3*inch, 2*inch])
        score_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495e')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(score_table)
        story.append(Spacer(1, 30))
        
        # Skills Analysis
        story.append(Paragraph("Skills Analysis", styles['Heading2']))
        story.append(Spacer(1, 10))
        
        if analysis_results['matched_skills']:
            story.append(Paragraph("✓ Matched Skills:", styles['Heading3']))
            matched_text = ", ".join(analysis_results['matched_skills'][:10])
            story.append(Paragraph(matched_text, styles['Normal']))
            story.append(Spacer(1, 10))
        
        if analysis_results['missing_skills']:
            story.append(Paragraph("✗ Missing Skills:", styles['Heading3']))
            missing_text = ", ".join(analysis_results['missing_skills'][:10])
            story.append(Paragraph(missing_text, styles['Normal']))
            story.append(Spacer(1, 20))
        
        # Recommendations
        story.append(Paragraph("Recommendations for Improvement", styles['Heading2']))
        story.append(Spacer(1, 10))
        
        for i, suggestion in enumerate(analysis_results['suggestions'], 1):
            story.append(Paragraph(f"{i}. {suggestion}", styles['Normal']))
            story.append(Spacer(1, 5))
        
        # Build PDF
        doc.build(story)
        buffer.seek(0)
        return buffer.read()

# Streamlit UI
def main():
    st.set_page_config(
        page_title="AI Resume Analyzer",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .score-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
    }
    .good-score {
        background-color: #d4edda;
        color: #155724;
    }
    .medium-score {
        background-color: #fff3cd;
        color: #856404;
    }
    .low-score {
        background-color: #f8d7da;
        color: #721c24;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.title("🤖 AI-Powered Resume Analyzer")
    st.markdown("### Optimize your resume for any job with AI-driven insights")
    
    # Load models
    with st.spinner("Loading AI models..."):
        nlp, sentence_model = load_nlp_models()
    
    # Initialize components
    resume_parser = ResumeParser(nlp)
    job_analyzer = JobDescriptionAnalyzer(nlp)
    matcher = ResumeJobMatcher(sentence_model)
    ats_checker = ATSChecker()
    report_generator = ReportGenerator()
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Instructions")
        st.markdown("""
        1. **Upload your resume** (PDF or DOCX)
        2. **Paste the job description**
        3. **Click 'Analyze'** to get insights
        4. **Download the report** (optional)
        """)
        
        st.header("🎯 Features")
        st.markdown("""
        - ✅ ATS Compatibility Check
        - 📊 Skill Gap Analysis
        - 💯 Fit Score Calculation
        - 📈 Improvement Suggestions
        - 📄 PDF Report Generation
        - 🔄 Multi-Resume Comparison
        """)
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["📤 Single Resume Analysis", "📊 Compare Multiple Resumes", "📝 ATS Checker"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            st.header("Upload Resume")
            uploaded_file = st.file_uploader(
                "Choose a file (PDF or DOCX)",
                type=['pdf', 'docx'],
                help="Upload your resume in PDF or DOCX format"
            )
            
            if uploaded_file:
                st.success(f"✅ File uploaded: {uploaded_file.name}")
                
                # Extract text based on file type
                if uploaded_file.type == "application/pdf":
                    resume_text = resume_parser.extract_text_from_pdf(uploaded_file)
                else:
                    resume_text = resume_parser.extract_text_from_docx(uploaded_file)
                
                with st.expander("Preview extracted text (first 500 characters)"):
                    st.text(resume_text[:500] + "...")
        
        with col2:
            st.header("Job Description")
            job_description = st.text_area(
                "Paste the job description here",
                height=300,
                placeholder="Paste the complete job description including requirements, responsibilities, and qualifications..."
            )
        
        # Analyze button
        if st.button("🔍 Analyze Resume", type="primary"):
            if uploaded_file and job_description:
                with st.spinner("Analyzing your resume... This may take a moment."):
                    # Parse resume
                    resume_data = resume_parser.parse_resume(resume_text)
                    
                    # Analyze job description
                    job_data = job_analyzer.analyze_job_description(job_description)
                    
                    # Match resume to job
                    match_results = matcher.match_resume_to_job(
                        resume_data, job_data, resume_text, job_description
                    )
                    
                    # ATS check
                    ats_results = ats_checker.check_ats_compatibility(
                        resume_text, 
                        'pdf' if uploaded_file.type == "application/pdf" else 'docx'
                    )
                    
                    # Store in session state for comparison
                    st.session_state.analyzed_resumes.append({
                        'filename': uploaded_file.name,
                        'results': match_results,
                        'resume_data': resume_data,
                        'ats_results': ats_results
                    })
                
                # Display results
                st.header("📊 Analysis Results")
                
                # Overall score display
                score = match_results['overall_score']
                col1, col2, col3 = st.columns(3)
                
                with col2:
                    if score >= 70:
                        st.markdown(f'<div class="score-box good-score">Fit Score: {score}%</div>', unsafe_allow_html=True)
                    elif score >= 50:
                        st.markdown(f'<div class="score-box medium-score">Fit Score: {score}%</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="score-box low-score">Fit Score: {score}%</div>', unsafe_allow_html=True)
                
                # Score breakdown
                st.subheader("Score Breakdown")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Skill Match", f"{match_results['skill_score']}%")
                with col2:
                    st.metric("Semantic Match", f"{match_results['semantic_score']}%")
                with col3:
                    st.metric("Keyword Match", f"{match_results['tfidf_score']}%")
                with col4:
                    st.metric("Experience Match", f"{match_results['experience_score']}%")
                
                # Skills analysis
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("✅ Matched Skills")
                    if match_results['matched_skills']:
                        for skill in match_results['matched_skills'][:10]:
                            st.write(f"• {skill}")
                    else:
                        st.write("No matching skills found")
                
                with col2:
                    st.subheader("❌ Missing Skills")
                    if match_results['missing_skills']:
                        for skill in match_results['missing_skills'][:10]:
                            st.write(f"• {skill}")
                    else:
                        st.write("All required skills matched!")
                
                # ATS Compatibility
                st.subheader("🔍 ATS Compatibility Check")
                ats_score = ats_results['score']
                
                if ats_results['is_ats_friendly']:
                    st.success(f"✅ ATS Friendly (Score: {ats_score}/100)")
                else:
                    st.warning(f"⚠️ ATS Issues Detected (Score: {ats_score}/100)")
                
                if ats_results['issues']:
                    st.write("**Critical Issues:**")
                    for issue in ats_results['issues']:
                        st.write(f"• ❌ {issue}")
                
                if ats_results['warnings']:
                    st.write("**Warnings:**")
                    for warning in ats_results['warnings']:
                        st.write(f"• ⚠️ {warning}")
                
                # Suggestions
                st.subheader("💡 Improvement Suggestions")
                for suggestion in match_results['suggestions']:
                    st.info(suggestion)
                
                # Generate PDF report
                st.subheader("📄 Download Analysis Report")
                pdf_bytes = report_generator.generate_pdf_report(match_results)
                
                st.download_button(
                    label="Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"resume_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )
            else:
                st.error("Please upload a resume and provide a job description")
    
    with tab2:
        st.header("Compare Multiple Resumes")
        
        # Multiple file upload
        uploaded_files = st.file_uploader(
            "Upload multiple resumes for comparison",
            type=['pdf', 'docx'],
            accept_multiple_files=True,
            help="Upload 2-5 resumes to compare against the same job description"
        )
        
        comparison_job_desc = st.text_area(
            "Job Description for Comparison",
            height=200,
            placeholder="Paste the job description to compare all resumes against..."
        )
        
        if st.button("🔍 Compare Resumes", type="primary"):
            if uploaded_files and comparison_job_desc:
                if len(uploaded_files) > 5:
                    st.error("Please upload maximum 5 resumes for comparison")
                elif len(uploaded_files) < 2:
                    st.error("Please upload at least 2 resumes for comparison")
                else:
                    comparison_results = []
                    
                    with st.spinner(f"Analyzing {len(uploaded_files)} resumes..."):
                        # Analyze job description once
                        job_data = job_analyzer.analyze_job_description(comparison_job_desc)
                        
                        for file in uploaded_files:
                            # Extract text
                            if file.type == "application/pdf":
                                text = resume_parser.extract_text_from_pdf(file)
                            else:
                                text = resume_parser.extract_text_from_docx(file)
                            
                            # Parse and match
                            resume_data = resume_parser.parse_resume(text)
                            match_results = matcher.match_resume_to_job(
                                resume_data, job_data, text, comparison_job_desc
                            )
                            
                            comparison_results.append({
                                'filename': file.name,
                                'score': match_results['overall_score'],
                                'skill_score': match_results['skill_score'],
                                'experience_score': match_results['experience_score'],
                                'matched_skills': len(match_results['matched_skills']),
                                'missing_skills': len(match_results['missing_skills'])
                            })
                    
                    # Sort by score
                    comparison_results = sorted(comparison_results, key=lambda x: x['score'], reverse=True)
                    
                    # Display comparison table
                    st.subheader("📊 Comparison Results")
                    
                    # Create DataFrame for display
                    df = pd.DataFrame(comparison_results)
                    df['Rank'] = range(1, len(df) + 1)
                    df = df[['Rank', 'filename', 'score', 'skill_score', 'experience_score', 'matched_skills', 'missing_skills']]
                    df.columns = ['Rank', 'Resume', 'Overall Score', 'Skill Score', 'Experience Score', 'Matched Skills', 'Missing Skills']
                    
                    # Style the dataframe
                    def highlight_best(s):
                        is_max = s == s.max()
                        return ['background-color: #d4edda' if v else '' for v in is_max]
                    
                    styled_df = df.style.apply(highlight_best, subset=['Overall Score', 'Skill Score', 'Experience Score', 'Matched Skills'])
                    st.dataframe(styled_df, use_container_width=True)
                    
                    # Winner announcement
                    st.success(f"🏆 Best Match: {comparison_results[0]['filename']} with {comparison_results[0]['score']}% fit score!")
                    
                    # Visualization
                    st.subheader("📈 Visual Comparison")
                    
                    # Create bar chart data
                    chart_data = pd.DataFrame({
                        'Resume': [r['filename'].replace('.pdf', '').replace('.docx', '')[:20] for r in comparison_results],
                        'Overall Score': [r['score'] for r in comparison_results],
                        'Skill Score': [r['skill_score'] for r in comparison_results],
                        'Experience Score': [r['experience_score'] for r in comparison_results]
                    })
                    
                    st.bar_chart(chart_data.set_index('Resume'))
            else:
                st.error("Please upload at least 2 resumes and provide a job description")
    
    with tab3:
        st.header("ATS Compatibility Checker")
        st.markdown("Check if your resume is ATS-friendly without job matching")
        
        ats_file = st.file_uploader(
            "Upload resume for ATS check",
            type=['pdf', 'docx'],
            key="ats_upload"
        )
        
        if ats_file:
            if st.button("🔍 Check ATS Compatibility", type="primary"):
                with st.spinner("Checking ATS compatibility..."):
                    # Extract text
                    if ats_file.type == "application/pdf":
                        text = resume_parser.extract_text_from_pdf(ats_file)
                    else:
                        text = resume_parser.extract_text_from_docx(ats_file)
                    
                    # Check ATS compatibility
                    ats_results = ats_checker.check_ats_compatibility(
                        text,
                        'pdf' if ats_file.type == "application/pdf" else 'docx'
                    )
                    
                    # Parse resume for additional insights
                    resume_data = resume_parser.parse_resume(text)
                
                # Display ATS results
                st.subheader("ATS Compatibility Results")
                
                # Score display
                score = ats_results['score']
                if score >= 80:
                    st.success(f"✅ Excellent ATS Compatibility: {score}/100")
                elif score >= 70:
                    st.info(f"📊 Good ATS Compatibility: {score}/100")
                elif score >= 60:
                    st.warning(f"⚠️ Fair ATS Compatibility: {score}/100")
                else:
                    st.error(f"❌ Poor ATS Compatibility: {score}/100")
                
                # Progress bar
                st.progress(score / 100)
                
                # Issues and warnings
                col1, col2 = st.columns(2)
                
                with col1:
                    if ats_results['issues']:
                        st.subheader("❌ Critical Issues")
                        for issue in ats_results['issues']:
                            st.write(f"• {issue}")
                    else:
                        st.subheader("✅ No Critical Issues")
                        st.write("Your resume passes basic ATS checks!")
                
                with col2:
                    if ats_results['warnings']:
                        st.subheader("⚠️ Warnings")
                        for warning in ats_results['warnings']:
                            st.write(f"• {warning}")
                    else:
                        st.subheader("✅ No Warnings")
                        st.write("Your resume formatting is optimal!")
                
                # Extracted information
                st.subheader("📋 Information Extracted")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Skills Found", len(resume_data.get('skills', [])))
                    if resume_data.get('skills'):
                        with st.expander("View Skills"):
                            for skill in resume_data['skills'][:15]:
                                st.write(f"• {skill}")
                
                with col2:
                    st.metric("Education Entries", len(resume_data.get('education', [])))
                    if resume_data.get('email'):
                        st.write(f"✅ Email: Found")
                    else:
                        st.write(f"❌ Email: Not Found")
                
                with col3:
                    st.metric("Experience Years", resume_data.get('experience_years', 0))
                    if resume_data.get('phone'):
                        st.write(f"✅ Phone: Found")
                    else:
                        st.write(f"❌ Phone: Not Found")
                
                # Best practices
                st.subheader("📚 ATS Best Practices")
                with st.expander("Click to view ATS optimization tips"):
                    st.markdown("""
                    **Format Guidelines:**
                    - Use standard fonts (Arial, Calibri, Times New Roman)
                    - Stick to simple bullet points (•, -, *)
                    - Avoid tables, text boxes, and columns
                    - Save as .docx for best compatibility
                    
                    **Content Guidelines:**
                    - Include standard section headings (Experience, Education, Skills)
                    - Use keywords from the job description
                    - Include both acronyms and full forms (e.g., "AI (Artificial Intelligence)")
                    - Quantify achievements with numbers
                    
                    **What to Avoid:**
                    - Headers and footers
                    - Images, graphics, or charts
                    - Fancy formatting or designs
                    - Special characters or symbols
                    """)

if __name__ == "__main__":
    main()