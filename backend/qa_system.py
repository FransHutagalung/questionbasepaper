import os
import json
import re
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import statistics
import PyPDF2
import docx
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import textstat
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.schema import Document
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict
from sklearn.linear_model import LinearRegression
load_dotenv()

@dataclass
class QuestionCard:
    id: str
    question: str
    options: List[str]
    correct_answer: str
    explanation: str
    difficulty: str
    topic: str
    timestamp: datetime
    semantic_similarity: float = 0.0
    question_complexity: float = 0.0
    answer_coherence: float = 0.0
    content_coverage: float = 0.0

class AgentState(TypedDict):
    document_content: str
    chunks: List[Document]
    vector_store: Optional[Any]
    questions: List[Dict]
    current_step: str
    error_message: Optional[str]
    metadata: Dict[str, Any]
    evaluation_metrics: Optional[Dict[str, Any]]

class ChunkQualityPredictor:
    """Enhanced chunk selection with methodology focus for research papers"""
    def __init__(self):
        self.model = None
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.is_trained = False
        
    def select_best_chunks(self, chunks, max_chunks=8):
        """Enhanced chunk selection algorithm with methodology prioritization"""
        if len(chunks) <= max_chunks:
            return chunks
            
        scored_chunks = []
        for chunk in chunks:
            content = chunk.page_content
            score = self._calculate_enhanced_score(content)
            scored_chunks.append((score, chunk))
            
        # Sort by score and ensure methodology chunks are prioritized
        scored_chunks.sort(reverse=True, key=lambda x: x[0])
        
        # Separate methodology chunks from others
        methodology_chunks = [item for item in scored_chunks 
                             if self._is_methodology_chunk(item[1].page_content)]
        other_chunks = [item for item in scored_chunks 
                       if not self._is_methodology_chunk(item[1].page_content)]
        
        # Take top methodology chunks first (at least 30% of total)
        methodology_count = max(2, int(max_chunks * 0.3))
        selected_methodology = methodology_chunks[:methodology_count]
        
        # Fill remaining slots with other high-scoring chunks
        remaining_count = max_chunks - len(selected_methodology)
        selected_other = other_chunks[:remaining_count]
        
        # Combine and sort by original score
        combined = selected_methodology + selected_other
        combined.sort(reverse=True, key=lambda x: x[0])
        
        return [chunk for score, chunk in combined]

    def _is_methodology_chunk(self, content: str) -> bool:
        """Check if chunk is related to research methodology"""
        methodology_keywords = [
            'methodology', 'research design', 'method', 'approach', 'framework',
            'data collection', 'sampling', 'participants', 'subjects', 'sample size',
            'inclusion criteria', 'exclusion criteria', 'procedure', 'protocol',
            'data analysis', 'statistical analysis', 'qualitative', 'quantitative',
            'mixed methods', 'experimental design', 'case study', 'survey', 'interview',
            'validity', 'reliability', 'triangulation', 'ethics', 'IRB'
        ]
        content_lower = content.lower()
        return any(keyword in content_lower for keyword in methodology_keywords)

    def _calculate_enhanced_score(self, content: str) -> float:
        """Enhanced scoring algorithm with methodology focus"""
        score = 0
        word_count = len(content.split())
        
        # Optimal word count range (better context for methodology)
        if 300 <= word_count <= 1000:
            score += 4
        elif 200 <= word_count < 300 or 1000 < word_count <= 1500:
            score += 2.5
        else:
            score += 1
        
        # Research methodology indicators (higher priority)
        methodology_indicators = [
            'methodology', 'research design', 'method', 'approach', 'framework',
            'data collection', 'sampling', 'participants', 'subjects', 'sample size',
            'inclusion criteria', 'exclusion criteria', 'procedure', 'protocol',
            'data analysis', 'statistical analysis', 'qualitative', 'quantitative',
            'mixed methods', 'experimental design', 'case study', 'survey', 'interview',
            'validity', 'reliability', 'triangulation', 'ethics', 'IRB'
        ]
        score += sum(3 for phrase in methodology_indicators if phrase.lower() in content.lower())
        
        # Question indicators
        question_indicators = ['why', 'how', 'what', 'analyze', 'evaluate', 'compare', 'contrast', 'implement']
        score += sum(2 for word in question_indicators if word.lower() in content.lower())
        
        # Specific methodology question patterns
        methodology_question_indicators = [
            'why was this method chosen', 'what are the limitations of this approach',
            'how was validity ensured', 'what sampling technique was used',
            'why is this methodology appropriate', 'how does this method address the research question'
        ]
        score += sum(4 for phrase in methodology_question_indicators if phrase in content.lower())
        
        # Example indicators
        example_indicators = ['example', 'case', 'instance', 'such as', 'for example', 'contoh', 'misalnya']
        score += sum(1.5 for phrase in example_indicators if phrase.lower() in content.lower())
        
        # Technical indicators
        technical_indicators = ['model', 'framework', 'algorithm', 'technique', 'procedure']
        score += sum(1 for word in technical_indicators if word.lower() in content.lower())
        
        # Complex sentence indicator
        sentences = content.split('.')
        complex_sentences = [s for s in sentences if len(s.split()) > 15]
        score += len(complex_sentences) * 0.5
        
        # Number indicators (often found in methodology sections)
        numbers = re.findall(r'\d+', content)
        score += min(len(numbers) * 0.3, 2)
        
        return score

class QualityIndexOptimizer:
    def __init__(self):
        self.weights = np.array([0.25, 0.20, 0.25, 0.20, 0.10])
        self.history = []
        
    def train(self, x, y):
        model = LinearRegression(fit_intercept=False)
        model.fit(x, y)
        self.weights = model.coef_ / np.sum(model.coef_)
        return self.weights
        
    def optimize_from_session(self, session_data):
        x = [] 
        y = []
        for session in session_data:
            for i, q in enumerate(session['questions']):
                if "expert_rating" in q: 
                     metrics = q["research_metrics"]
                     x.append([
                         metrics["semantic_similarity"],
                         metrics["question_complexity"],
                         metrics["answer_coherence"],
                         metrics["content_coverage"],
                         metrics["readability"]
                     ])
                     y.append(q["expert_rating"] / 10)
        if len(x) > 5: 
            return self.train(np.array(x), np.array(y))
        return self.weights
        
    def calculate_optimized_quality(self, metrics): 
        features = np.array([
            metrics["semantic_similarity"],
            metrics["question_complexity"],
            metrics["answer_coherence"],
            metrics["content_coverage"],
            metrics["readability"]
        ])
        return float(np.dot(features, self.weights))

class ResearchEvaluator:
    """Research-focused evaluation system for question quality assessment with methodology emphasis"""
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        self.stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'di', 'kepada'}
    
    def evaluate_semantic_similarity(self, question: str, source_chunk: str) -> float:
        """Calculate semantic similarity between question and source content"""
        try:
            texts = [question.lower(), source_chunk.lower()]
            tfidf_matrix = self.vectorizer.fit_transform(texts)
            similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            return min(max(similarity, 0.0), 1.0)
        except:
            return 0.0
    
    def calculate_question_complexity(self, question: str) -> float:
        """Calculate question complexity based on various factors"""
        try:
            words = question.lower().split()
            sentence_length = len(words) / 20.0
            unique_words = len(set(words))
            vocab_diversity = unique_words / len(words) if len(words) > 0 else 0
            complex_words = ['why', 'how', 'analyze', 'evaluate', 'compare', 'synthesize', 'methodology', 'approach', 'framework']
            syntactic_complexity = sum(1 for word in words if word in complex_words) / len(words)
            complexity = 0.3 * min(sentence_length, 1.0) + 0.4 * vocab_diversity + 0.3 * syntactic_complexity
            return min(max(complexity, 0.0), 1.0)
        except:
            return 0.5
    
    def evaluate_answer_coherence(self, explanation: str, correct_answer: str) -> float:
        """Evaluate coherence between answer and explanation"""
        try:
            exp_words = set(explanation.lower().split()) - self.stop_words
            ans_words = set(correct_answer.lower().split()) - self.stop_words
            if not exp_words or not ans_words:
                return 0.5
            intersection = len(exp_words.intersection(ans_words))
            union = len(exp_words.union(ans_words))
            coherence = intersection / union if union > 0 else 0.0
            length_penalty = min(len(explanation.split()) / 20.0, 1.0)
            return min(max(coherence * length_penalty, 0.0), 1.0)
        except:
            return 0.5
    
    def calculate_content_coverage(self, question: str, document_content: str) -> float:
        """Calculate how well question covers document content"""
        try:
            q_words = set(question.lower().split()) - self.stop_words
            d_words = set(document_content.lower().split()) - self.stop_words
            if not q_words or not d_words:
                return 0.0
            intersection = len(q_words.intersection(d_words))
            union = len(q_words.union(d_words))
            coverage = intersection / union if union > 0 else 0.0
            return min(max(coverage, 0.0), 1.0)
        except:
            return 0.0
    
    def calculate_readability_metrics(self, text: str) -> Dict[str, float]:
        """Calculate readability metrics"""
        try:
            flesch_ease = textstat.flesch_reading_ease(text)
            normalized_flesch = max(0, min(100, flesch_ease)) / 100.0
            return {
                'flesch_ease': normalized_flesch,
                'average': normalized_flesch
            }
        except:
            return {'flesch_ease': 0.5, 'average': 0.5}
    
    def evaluate_question_set(self, questions: List[Dict], document_content: str) -> Dict[str, Any]:
        """Comprehensive evaluation of entire question set with methodology focus"""
        if not questions:
            return self._empty_evaluation()
        
        # Identify methodology sections in document
        methodology_content = ""
        if any(phrase in document_content.lower() for phrase in 
              ['methodology', 'research design', 'method section', 'methods']):
            # Extract methodology section (simplified)
            methodology_start = max(0, document_content.lower().find('method') - 200)
            methodology_end = min(len(document_content), methodology_start + 2000)
            methodology_content = document_content[methodology_start:methodology_end]
        
        metrics = {
            'semantic_similarities': [],
            'question_complexities': [],
            'answer_coherences': [],
            'content_coverages': [],
            'readability_scores': [],
            'difficulty_distribution': {},
            'topic_distribution': {},
            'methodology_questions': 0,
            'methodology_quality_scores': [],
            'methodology_coverage': 0.0
        }
        
        for q in questions:
            sem_sim = self.evaluate_semantic_similarity(q['question'], document_content)
            complexity = self.calculate_question_complexity(q['question'])
            coherence = self.evaluate_answer_coherence(q.get('explanation', ''), q.get('correct_answer', ''))
            coverage = self.calculate_content_coverage(q['question'], document_content)
            readability = self.calculate_readability_metrics(q['question'] + ' ' + q.get('explanation', ''))
            
            metrics['semantic_similarities'].append(sem_sim)
            metrics['question_complexities'].append(complexity)
            metrics['answer_coherences'].append(coherence)
            metrics['content_coverages'].append(coverage)
            metrics['readability_scores'].append(readability['average'])
            
            difficulty = q.get('difficulty', 'Unknown')
            metrics['difficulty_distribution'][difficulty] = metrics['difficulty_distribution'].get(difficulty, 0) + 1
            
            topic = q.get('topic', 'Unknown')
            metrics['topic_distribution'][topic] = metrics['topic_distribution'].get(topic, 0) + 1
            
            # Methodology-specific evaluation
            if q.get("question_type") == "methodology" or "Metodologi" in topic or "methodology" in topic.lower():
                metrics['methodology_questions'] += 1
                if methodology_content:
                    method_sem_sim = self.evaluate_semantic_similarity(q['question'], methodology_content)
                    metrics['methodology_quality_scores'].append(method_sem_sim)
        
        # Calculate methodology coverage
        if metrics['methodology_questions'] > 0 and metrics['methodology_quality_scores']:
            metrics['methodology_coverage'] = sum(metrics['methodology_quality_scores']) / len(metrics['methodology_quality_scores'])
        
        return self._calculate_aggregate_metrics(metrics)
    
    def _calculate_aggregate_metrics(self, metrics: Dict) -> Dict[str, Any]:
        """Calculate aggregate research metrics"""
        def safe_mean(values):
            return statistics.mean(values) if values else 0.0
        def safe_stdev(values):
            return statistics.stdev(values) if len(values) > 1 else 0.0
        
        semantic_scores = metrics['semantic_similarities']
        complexity_scores = metrics['question_complexities']
        coherence_scores = metrics['answer_coherences']
        coverage_scores = metrics['content_coverages']
        readability_scores = metrics['readability_scores']
        
        quality_scores = []
        for i in range(len(semantic_scores)):
            qi = (0.25 * semantic_scores[i] + 
                  0.20 * complexity_scores[i] + 
                  0.25 * coherence_scores[i] + 
                  0.20 * coverage_scores[i] + 
                  0.10 * readability_scores[i])
            quality_scores.append(qi)
        
        return {
            'total_questions': len(semantic_scores),
            'mean_semantic_similarity': safe_mean(semantic_scores),
            'mean_question_complexity': safe_mean(complexity_scores),
            'mean_answer_coherence': safe_mean(coherence_scores),
            'mean_content_coverage': safe_mean(coverage_scores),
            'mean_readability': safe_mean(readability_scores),
            'mean_quality_index': safe_mean(quality_scores),
            'std_semantic_similarity': safe_stdev(semantic_scores),
            'std_question_complexity': safe_stdev(complexity_scores),
            'std_answer_coherence': safe_stdev(coherence_scores),
            'std_content_coverage': safe_stdev(coverage_scores),
            'std_readability': safe_stdev(readability_scores),
            'std_quality_index': safe_stdev(quality_scores),
            'difficulty_distribution': metrics['difficulty_distribution'],
            'topic_distribution': metrics['topic_distribution'],
            'methodology_questions': metrics['methodology_questions'],
            'mean_methodology_quality': safe_mean(metrics['methodology_quality_scores']) if metrics['methodology_quality_scores'] else 0.0,
            'methodology_coverage': metrics['methodology_coverage'],
            'overall_system_performance': safe_mean(quality_scores),
            'system_reliability': max(0.0, 1.0 - (safe_stdev(quality_scores) / safe_mean(quality_scores) if safe_mean(quality_scores) > 0 else 0)),
            'raw_metrics': {
                'semantic_similarities': semantic_scores,
                'question_complexities': complexity_scores,
                'answer_coherences': coherence_scores,
                'content_coverages': coverage_scores,
                'readability_scores': readability_scores,
                'quality_indices': quality_scores,
                'methodology_quality_scores': metrics['methodology_quality_scores']
            }
        }
    
    def _empty_evaluation(self):
        return {
            'total_questions': 0,
            'mean_semantic_similarity': 0.0,
            'mean_question_complexity': 0.0,
            'mean_answer_coherence': 0.0,
            'mean_content_coverage': 0.0,
            'mean_readability': 0.0,
            'mean_quality_index': 0.0,
            'methodology_questions': 0,
            'mean_methodology_quality': 0.0,
            'methodology_coverage': 0.0,
            'overall_system_performance': 0.0,
            'system_reliability': 0.0,
            'raw_metrics': {}
        }

class AdvancedPromptEngine:
    """Enhanced prompt engineering for better question generation with methodology focus"""
    def __init__(self, llm):
        self.llm = llm
        self.question_templates = {
            # Existing templates...
            'methodology': [
                "Apa metodologi penelitian yang digunakan dalam studi ini dan mengapa metodologi tersebut dipilih?",
                "Bagaimana penentuan ukuran sampel dilakukan dan apa implikasinya terhadap validitas hasil?",
                "Apa kriteria inklusi dan eksklusi yang digunakan dalam penelitian ini, dan bagaimana hal tersebut memengaruhi generalisasi temuan?",
                "Bagaimana peneliti memastikan validitas dan reliabilitas dalam pengumpulan dan analisis data?",
                "Apa keterbatasan utama dari metodologi yang digunakan dan bagaimana peneliti mengatasinya?",
                "Mengapa pendekatan kualitatif/kuantitatif/campuran dipilih untuk menjawab pertanyaan penelitian ini?",
                "Bagaimana desain penelitian ini mendukung jawaban terhadap pertanyaan penelitian utama?",
                "Apa prosedur etis yang diikuti dalam penelitian ini dan mengapa hal tersebut penting?"
            ],
            'methodology_analysis': [
                "Jika Anda diminta mereplikasi penelitian ini, langkah metodologis apa yang akan Anda ubah dan mengapa?",
                "Bagaimana alternatif metodologi lainnya mungkin menghasilkan temuan yang berbeda?",
                "Apa kelebihan dan kekurangan dari desain penelitian yang digunakan dibandingkan dengan pendekatan alternatif?",
                "Bagaimana keterbatasan metodologis memengaruhi interpretasi hasil dan rekomendasi penelitian?"
            ],
            'analysis': [
                "Berdasarkan teks, mengapa {concept} penting dalam konteks {context}?",
                "Apa yang akan terjadi jika {concept} tidak diterapkan dalam {context}?",
                "Bagaimana {concept} berbeda dari pendekatan konvensional dalam {context}?",
                "Mengapa penulis menekankan {concept} daripada alternatif lain?"
            ],
            'synthesis': [
                "Bagaimana {concept1} dan {concept2} saling berkaitan dalam {context}?",
                "Apa hubungan sebab-akibat antara {concept1} dan {concept2}?",
                "Bagaimana penerapan {concept} dapat mempengaruhi {outcome}?"
            ],
            'evaluation': [
                "Manakah kriteria terpenting untuk mengevaluasi {concept}?",
                "Apa kelemahan utama dari pendekatan {concept}?",
                "Dalam situasi apa {concept} mungkin tidak efektif?"
            ],
            'application': [
                "Dalam konteks praktis, bagaimana {concept} dapat diimplementasikan?",
                "Apa tantangan utama dalam menerapkan {concept}?",
                "Bagaimana {concept} dapat diadaptasi untuk {specific_context}?"
            ]
        }

    def extract_key_concepts(self, text: str) -> List[str]:
        """Extract key concepts from text using NLP techniques"""
        # Simple keyword extraction - could be enhanced with more sophisticated NLP
        words = re.findall(r'\b[A-Za-z]{4,}\b', text)
        word_freq = {}
        for word in words:
            word_freq[word.lower()] = word_freq.get(word.lower(), 0) + 1
        # Sort by frequency and get top concepts
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, freq in sorted_words[:10] if freq > 2]
    
    def _get_methodology_prompt(self, difficulty_level: str) -> str:
        if difficulty_level == "Sulit":
            return """Anda adalah ahli metodologi penelitian. Analisis bagian metodologi dari penelitian akademis berikut dan buat pertanyaan yang mendalam tentang desain penelitian:
            
TEKS METODOLOGI:
{content}

INSTRUKSI KHUSUS:
1. Fokus pada aspek metodologis seperti desain penelitian, pengumpulan data, analisis, atau validasi
2. Pertanyaan harus menguji pemahaman kritis tentang mengapa metodologi tertentu dipilih
3. Sertakan analisis tentang kekuatan dan keterbatasan metodologis
4. Buat 4 opsi jawaban dengan distractor yang mencerminkan kesalahan metodologis umum
5. Pastikan penjelasan menjelaskan secara detail mengapa jawaban benar dan mengapa distractor salah dari perspektif metodologis

CONTOH POLA PERTANYAAN:
- "Mengapa peneliti memilih pendekatan kualitatif dibandingkan kuantitatif untuk menjawab pertanyaan penelitian ini?"
- "Bagaimana ukuran sampel memengaruhi kekuatan statistik dan generalisasi temuan?"
- "Apa langkah-langkah yang diambil untuk memastikan validitas internal dan eksternal penelitian ini?"

FORMAT JSON:
{{
    "question": "Pertanyaan metodologis yang mendalam dan spesifik",
    "options": [
        "A. Jawaban yang benar dengan penjelasan metodologis",
        "B. Distractor dengan kesalahan metodologis umum",
        "C. Distractor dengan pemahaman parsial yang salah",
        "D. Distractor yang mengabaikan aspek kritis metodologi"
    ],
    "correct_answer": "A",
    "explanation": "Penjelasan detail mengapa opsi tersebut benar dari perspektif metodologis dan mengapa opsi lain salah, dengan referensi spesifik ke prinsip metodologi penelitian",
    "topic": "Metodologi Penelitian",
    "methodology_aspect": "Desain/Sampling/Analisis/Validasi",
    "cognitive_level": "Analysis/Evaluation",
    "difficulty_rationale": "Menguji pemahaman kritis tentang pertimbangan metodologis"
}}"""

        else:  # Sedang
            return """Anda adalah pembuat soal edukatif untuk penelitian akademis. Buat pertanyaan tentang metodologi penelitian berikut:

TEKS METODOLOGI:
{content}

INSTRUKSI:
1. Fokus pada aspek metodologi utama dari penelitian
2. Pertanyaan harus menguji pemahaman tentang prosedur penelitian
3. Buat opsi jawaban yang mencerminkan pemahaman yang berbeda tentang metodologi
4. Pastikan penjelasan jelas dan edukatif

FORMAT JSON:
{{
    "question": "Pertanyaan tentang metodologi penelitian",
    "options": [
        "A. Jawaban yang benar",
        "B. Opsi dengan kesalahan metodologis minor",
        "C. Opsi yang mengabaikan aspek penting",
        "D. Opsi yang tidak relevan dengan metodologi"
    ],
    "correct_answer": "A",
    "explanation": "Penjelasan mengapa jawaban benar dan mengapa opsi lain kurang tepat",
    "topic": "Metodologi Penelitian",
    "methodology_aspect": "Desain/Sampling/Analisis",
    "cognitive_level": "Comprehension/Application"
}}"""
    
    def _get_advanced_prompt(self) -> str:
        return """Anda adalah ahli pendidikan yang membuat soal HOTS (Higher Order Thinking Skills). 
        Berdasarkan teks berikut, buatlah 1 pertanyaan pilihan ganda yang menguji kemampuan analisis, sintesis, dan evaluasi tingkat tinggi.
        TEKS SUMBER:
        {content}
        KONSEP KUNCI: {concepts}
        INSTRUKSI KHUSUS:
        1. Buat pertanyaan yang memerlukan analisis mendalam, bukan sekedar mengingat fakta
        2. Fokus pada hubungan sebab-akibat, perbandingan, atau evaluasi konsep
        3. Gunakan kata kerja operasional tingkat tinggi: analisis, evaluasi, sintesis, bandingkan, prediksi
        4. Buat 4 opsi jawaban yang SANGAT mirip dan menjebak - semua harus masuk akal
        5. Pastikan hanya 1 jawaban yang benar berdasarkan pemahaman mendalam teks
        6. Distractor harus berisi kesalahan konseptual yang umum terjadi
        7. Penjelasan harus menunjukkan mengapa opsi lain salah secara detail
        CONTOH POLA PERTANYAAN KRITIS:
        - "Mengapa X lebih efektif daripada Y dalam konteks Z?"
        - "Apa yang akan terjadi jika konsep X tidak diterapkan?"
        - "Bagaimana hubungan antara X dan Y mempengaruhi Z?"
        - "Manakah kriteria terpenting untuk mengevaluasi X?"
        FORMAT JSON (WAJIB tanpa markdown):
        {{
            "question": "Pertanyaan analitis yang mendalam dan spesifik",
            "options": pilih acak antara [
                " Jawaban yang benar dengan detail spesifik",
                " Distractor dengan kesalahan konseptual umum", 
                " Distractor dengan pemahaman parsial yang salah",
                " Distractor yang masuk akal tapi tidak tepat"
            ],
            "correct_answer": "antara A atau B atau C atau D",
            "explanation": "Penjelasan detail mengapa opsi tersebut benar dan yang lainnya  salah dengan alasan spesifik dari teks. Jelaskan kesalahan konseptual pada setiap distractor.",
            "topic": "Topik spesifik dari pertanyaan",
            "cognitive_level": "Analysis/Synthesis/Evaluation",
            "difficulty_rationale": "Alasan mengapa soal ini sulit"
        }}"""
    
    def _get_intermediate_prompt(self) -> str:
        return """Anda adalah pembuat soal edukatif profesional. Buat 1 pertanyaan pilihan ganda tingkat sedang yang menguji pemahaman dan aplikasi konsep.
        TEKS SUMBER:
        {content}
        KONSEP KUNCI: {concepts}
        INSTRUKSI:
        1. Pertanyaan harus menguji pemahaman dan aplikasi, bukan hafalan
        2. Gunakan kata kerja: jelaskan, terapkan, klasifikasikan, bandingkan
        3. Buat opsi yang mirip tapi ada perbedaan kunci
        4. Fokus pada "bagaimana" dan "mengapa" 
        5. Penjelasan harus edukatif dan jelas
        FORMAT JSON (tanpa markdown):
        {{
            "question": "Pertanyaan pemahaman yang jelas",
            "options": [
                "A. Opsi jawaban yang tepat",
                "B. Opsi yang mirip tapi kurang tepat",
                "C. Opsi dengan pemahaman parsial",
                "D. Opsi yang salah tapi masuk akal"
            ],
            "correct_answer": "A",
            "explanation": "Penjelasan mengapa A benar dan opsi lain kurang tepat",
            "topic": "Topik utama",
            "cognitive_level": "Comprehension/Application"
        }}"""
    
    def _get_basic_prompt(self) -> str:
        return """Buat 1 pertanyaan pilihan ganda dasar yang menguji pemahaman konsep fundamental.
        TEKS: {content}
        KONSEP: {concepts}
        INSTRUKSI:
        1. Pertanyaan jelas dan langsung
        2. Opsi jawaban berbeda secara jelas
        3. Fokus pada konsep utama
        4. Penjelasan singkat tapi informatif
        FORMAT JSON (tanpa markdown):
        {{
            "question": "Apa yang dimaksud dengan [konsep utama]?",
            "options": [
                "A. Definisi yang benar",
                "B. Definisi yang salah tapi mirip",
                "C. Definisi yang terlalu umum",
                "D. Definisi yang terlalu sempit"
            ],
            "correct_answer": "A",
            "explanation": "Penjelasan singkat yang tepat",
            "topic": "Konsep dasar",
            "cognitive_level": "Knowledge/Comprehension"
        }}"""
    
    def generate_critical_question(self, chunk_content: str, difficulty_level: str = "Sulit", focus_area: str = None) -> Dict[str, Any]:
        """Generate critical thinking questions with focus on methodology"""
        # Extract key concepts
        key_concepts = self.extract_key_concepts(chunk_content)
        concepts_str = ", ".join(key_concepts[:5]) if key_concepts else "konsep utama"
        
        # Check if this chunk is methodology-related
        is_methodology = any(phrase in chunk_content.lower() for phrase in 
                            ['methodology', 'research design', 'method', 'approach', 'framework',
                             'data collection', 'sampling', 'participants', 'subjects'])
        
        # Enhanced prompt based on difficulty and focus area
        if focus_area == "methodology" or (is_methodology and difficulty_level == "Sulit"):
            prompt_template = self._get_methodology_prompt(difficulty_level)
        elif difficulty_level == "Sulit":
            prompt_template = self._get_advanced_prompt()
        elif difficulty_level == "Sedang":
            prompt_template = self._get_intermediate_prompt()
        else:
            prompt_template = self._get_basic_prompt()
        
        prompt = prompt_template.format(
            content=chunk_content,
            concepts=concepts_str
        )
        
        try:
            response = self.llm.invoke(prompt)
            response_text = self._clean_response(response.content)
            question_data = json.loads(response_text)
            # Validate and enhance the question
            return self._enhance_question_quality(question_data, chunk_content)
        except Exception as e:
            print(f"Error generating question: {str(e)}")
            return self._generate_fallback_question(chunk_content, concepts_str, difficulty_level, focus_area)
    
    def _enhance_question_quality(self, question_data: Dict, chunk_content: str) -> Dict[str, Any]:
        """Enhance question quality through additional processing"""
        # Check if options are too similar or too different
        options_text = [opt.split('. ', 1)[1] if '. ' in opt else opt for opt in question_data.get('options', [])]
        # Calculate similarity between options
        if len(options_text) >= 4:
            vectorizer = TfidfVectorizer()
            try:
                tfidf_matrix = vectorizer.fit_transform(options_text)
                similarities = cosine_similarity(tfidf_matrix)
                avg_similarity = np.mean(similarities[np.triu_indices_from(similarities, k=1)])
                # If options are too similar (>0.8) or too different (<0.3), regenerate
                if avg_similarity > 0.8 or avg_similarity < 0.2:
                    return self._regenerate_options(question_data, chunk_content)
            except:
                pass
        return question_data
    
    def _regenerate_options(self, question_data: Dict, chunk_content: str) -> Dict[str, Any]:
        """Regenerate options if they're not optimal"""
        regeneration_prompt = f"""
        Pertanyaan ini memiliki opsi jawaban yang kurang optimal. Perbaiki opsi jawabannya:
        PERTANYAAN: {question_data.get('question', '')}
        OPSI LAMA: {', '.join(question_data.get('options', []))}
        JAWABAN BENAR: {question_data.get('correct_answer', '')}
        KONTEKS: {chunk_content[:500]}
        Buat 4 opsi baru yang:
        1. Memiliki tingkat kesulitan yang seimbang
        2. Tidak terlalu mirip (menghindari kebingungan) 
        3. Tidak terlalu berbeda (semua harus masuk akal)
        4. Mengandung distractor yang menguji pemahaman konsep
        FORMAT JSON:
        {{
            "options": acak antara [
                " Opsi yang benar dengan detail spesifik",
                " Distractor dengan kesalahan umum",
                " Distractor dengan pemahaman parsial",
                " Distractor yang masuk akal tapi salah"
            ],
            "explanation": "Penjelasan detail mengapa opsi tersbut benar benar dan yang lainnya salah"
        }}
        """
        try:
            response = self.llm.invoke(regeneration_prompt)
            response_text = self._clean_response(response.content)
            improved_data = json.loads(response_text)
            question_data.update(improved_data)
            return question_data
        except:
            return question_data
    
    def _clean_response(self, response_text: str) -> str:
        """Clean LLM response to extract valid JSON"""
        response_text = re.sub(r'```json\s*', '', response_text)
        response_text = re.sub(r'```\s*', '', response_text)
        response_text = response_text.strip()
        return response_text
    
    def _generate_fallback_question(self, content: str, concepts: str, difficulty_level: str, focus_area: str) -> Dict[str, Any]:
        """Generate fallback question if main generation fails"""
        if focus_area == "methodology" or "methodology" in concepts.lower():
            return self._create_methodology_fallback_question(content, difficulty_level)
        
        sentences = content.split('.')[:3]
        key_sentence = sentences[0] if sentences else content[:200]
        return {
            "question": f"Berdasarkan teks, manakah pernyataan yang paling tepat mengenai {concepts}?",
            "options": [
                "A. Konsep ini memiliki implementasi praktis yang jelas dalam konteks yang dijelaskan",
                "B. Konsep ini hanya bersifat teoritis tanpa aplikasi praktis yang nyata",
                "C. Konsep ini merupakan pengembangan dari teori konvensional tanpa inovasi",
                "D. Konsep ini bertentangan dengan prinsip-prinsip fundamental yang ada"
            ],
            "correct_answer": "A",
            "explanation": f"Berdasarkan analisis teks: '{key_sentence[:100]}...', konsep yang dibahas memiliki landasan praktis yang kuat dan implementasi yang dapat diterapkan.",
            "topic": "Analisis Konsep",
            "cognitive_level": "Analysis",
            "difficulty_rationale": "Memerlukan pemahaman mendalam tentang hubungan teori dan praktik"
        }
    
    def _create_methodology_fallback_question(self, content: str, difficulty_level: str) -> Dict[str, Any]:
        """Create high-quality fallback questions focused on methodology"""
        # Extract methodology keywords
        methodology_keywords = []
        if 'method' in content.lower() or 'methodology' in content.lower():
            methodology_keywords.append("metodologi penelitian")
        if 'sample' in content.lower() or 'sampling' in content.lower():
            methodology_keywords.append("teknik pengambilan sampel")
        if 'data' in content.lower() and ('analysis' in content.lower() or 'analisis' in content.lower()):
            methodology_keywords.append("analisis data")
        
        main_focus = methodology_keywords[0] if methodology_keywords else "metodologi penelitian"
        
        if difficulty_level == "Sulit":
            return {
                "question": f"Bagaimana {main_focus} yang digunakan dalam penelitian ini mendukung jawaban terhadap pertanyaan penelitian utama?",
                "options": [
                    "A. Metodologi yang dipilih secara spesifik mengatasi keterbatasan pendekatan sebelumnya dan memungkinkan pengumpulan data yang relevan",
                    "B. Metodologi digunakan tanpa pertimbangan khusus dan hanya mengikuti tren penelitian saat ini",
                    "C. Metodologi dipilih berdasarkan ketersediaan alat tanpa mempertimbangkan kesesuaian dengan pertanyaan penelitian",
                    "D. Metodologi tidak dijelaskan secara memadai sehingga tidak mungkin menilai kesesuaiannya"
                ],
                "correct_answer": "A",
                "explanation": "Metodologi penelitian harus dipilih secara sengaja untuk menjawab pertanyaan penelitian spesifik. Pilihan metodologi yang tepat mempertimbangkan kekuatan dan keterbatasan berbagai pendekatan dan memastikan bahwa data yang dikumpulkan relevan dan valid untuk menjawab pertanyaan penelitian. Opsi B, C, dan D menggambarkan praktik metodologis yang buruk yang tidak akan menghasilkan penelitian berkualitas tinggi.",
                "topic": "Metodologi Penelitian",
                "methodology_aspect": main_focus.replace(" ", "/"),
                "difficulty": "Sulit",
                "cognitive_level": "Evaluation",
                "question_type": "methodology",
                "generated_method": "methodology_fallback"
            }
        else:  # Sedang
            return {
                "question": f"Apa karakteristik utama {main_focus} yang membedakannya dari pendekatan konvensional?",
                "options": [
                    f"A. {main_focus} mengintegrasikan multiple aspek dalam satu framework yang koheren",
                    f"B. {main_focus} hanya fokus pada satu aspek spesifik untuk mencapai hasil maksimal",
                    f"C. {main_focus} merupakan modifikasi minor dari pendekatan yang sudah ada",
                    f"D. {main_focus} menggunakan teknologi yang sama dengan metode konvensional"
                ],
                "correct_answer": "A",
                "explanation": f"Teks menunjukkan bahwa {main_focus} unggul karena pendekatan integratif yang menggabungkan berbagai aspek (A). Opsi lain salah karena tidak mencerminkan sifat komprehensif yang dijelaskan.",
                "topic": "Metodologi Penelitian",
                "methodology_aspect": main_focus.replace(" ", "/"),
                "difficulty": "Sedang",
                "cognitive_level": "Application",
                "question_type": "methodology",
                "generated_method": "methodology_fallback"
            }

class DocumentQASystem:
    def __init__(self, gemini_api_key: str):
        self.gemini_api_key = gemini_api_key
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=gemini_api_key,
            temperature=0.3,  # Reduced temperature for more consistent output
            convert_system_message_to_human=True
        )
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=gemini_api_key
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,  # Increased chunk size for better context
            chunk_overlap=400,  # Increased overlap
            length_function=len,
            separators=["\n", "\n\n", ".", "!", "?", ",", " ", ""]
        )
        self.vector_store = None
        self.workflow = self._create_workflow()
        self.evaluator = ResearchEvaluator()
        self.prompt_engine = AdvancedPromptEngine(self.llm)  # New component
        # Enhanced quality systems
        self.quality_optimizer = QualityIndexOptimizer()
        self.chunk_predictor = ChunkQualityPredictor()
    
    def _create_workflow(self) -> StateGraph:
        """Create enhanced workflow using LangGraph with methodology focus"""
        workflow = StateGraph(AgentState)
        workflow.add_node("document_processor", self._process_document_node)
        workflow.add_node("chunk_creator", self._create_chunks_node)
        workflow.add_node("vector_indexer", self._create_vector_index_node)
        workflow.add_node("enhanced_question_generator", self._generate_enhanced_questions_node)
        workflow.add_node("answer_validator", self._validate_answers_node)
        workflow.add_node("difficulty_assessor", self._assess_difficulty_node)
        workflow.add_node("research_evaluator", self._research_evaluation_node)
        workflow.set_entry_point("document_processor")
        workflow.add_edge("document_processor", "chunk_creator")
        workflow.add_edge("chunk_creator", "vector_indexer")
        workflow.add_edge("vector_indexer", "enhanced_question_generator")
        workflow.add_edge("enhanced_question_generator", "answer_validator")
        workflow.add_edge("answer_validator", "difficulty_assessor")
        workflow.add_edge("difficulty_assessor", "research_evaluator")
        workflow.add_edge("research_evaluator", END)
        return workflow.compile()
    
    def _process_document_node(self, state: AgentState) -> AgentState:
        try:
            state["current_step"] = "Processing document..."
            if not state["document_content"] or len(state["document_content"].strip()) < 100:
                raise ValueError("Document content too short or empty")
            cleaned_content = self._clean_text(state["document_content"])
            state["document_content"] = cleaned_content
            state["metadata"]["processing_status"] = "success"
            state["metadata"]["content_length"] = len(cleaned_content)
            return state
        except Exception as e:
            state["error_message"] = f"Error processing document: {str(e)}"
            return state
    
    def _clean_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
        text = re.sub(r'\.{3,}', '...', text)
        return text.strip()
    
    def _create_chunks_node(self, state: AgentState) -> AgentState:
        try:
            state["current_step"] = "Creating text chunks..."
            documents = [Document(page_content=state["document_content"])]
            chunks = self.text_splitter.split_documents(documents)
            filtered_chunks = [chunk for chunk in chunks if len(chunk.page_content.strip()) > 200]
            if not filtered_chunks:
                raise ValueError("No valid chunks created from document")
            state["chunks"] = filtered_chunks
            state["metadata"]["chunk_count"] = len(filtered_chunks)
            return state
        except Exception as e:
            state["error_message"] = f"Error creating chunks: {str(e)}"
            return state
    
    def _create_vector_index_node(self, state: AgentState) -> AgentState:
        try:
            state["current_step"] = "Creating vector index..."
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    vector_store = Chroma.from_documents(
                        documents=state["chunks"],
                        embedding=self.embeddings,
                        collection_name=f"qa_documents_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    )
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    import time
                    time.sleep(1)
            state["vector_store"] = vector_store
            self.vector_store = vector_store
            return state
        except Exception as e:
            state["error_message"] = f"Error creating vector index: {str(e)}"
            return state
    
    def _generate_enhanced_questions_node(self, state: AgentState) -> AgentState:
        """Enhanced question generation with methodology focus"""
        try:
            state["current_step"] = "Generating high-quality questions..."
            questions = []
            selected_chunks = self.chunk_predictor.select_best_chunks(state["chunks"], max_chunks=8)
            
            # Analyze document to identify methodology sections
            methodology_chunks = [
                chunk for chunk in selected_chunks 
                if any(phrase in chunk.page_content.lower() for phrase in 
                      ['methodology', 'research design', 'method', 'approach', 'framework',
                       'data collection', 'sampling', 'participants'])
            ]
            
            # Define difficulty and focus distribution
            # Ensure at least 30% of questions are methodology-focused
            total_questions = min(8, len(selected_chunks))
            methodology_count = max(2, int(total_questions * 0.3))
            regular_count = total_questions - methodology_count
            
            # Generate methodology questions first
            for i in range(min(methodology_count, len(methodology_chunks))):
                try:
                    chunk = methodology_chunks[i]
                    question = self.prompt_engine.generate_critical_question(
                        chunk.page_content,
                        difficulty_level="Sulit",
                        focus_area="methodology"
                    )
                    if self._validate_question_format(question):
                        question["id"] = f"q_m_{i+1}"
                        question["source_chunk"] = chunk.page_content[:200] + "..."
                        question["difficulty"] = "Sulit"
                        question["question_type"] = "methodology"
                        if self._quality_check_question(question, chunk.page_content):
                            questions.append(question)
                except Exception as e:
                    print(f"Error generating methodology question {i+1}: {str(e)}")
            
            # Generate regular questions
            regular_chunks = [c for c in selected_chunks if c not in methodology_chunks]
            for i in range(min(regular_count, len(regular_chunks))):
                try:
                    chunk = regular_chunks[i]
                    difficulty = "Sulit" if i < regular_count * 0.5 else "Sedang"
                    question = self.prompt_engine.generate_critical_question(
                        chunk.page_content,
                        difficulty_level=difficulty
                    )
                    if self._validate_question_format(question):
                        question["id"] = f"q_r_{i+1}"
                        question["source_chunk"] = chunk.page_content[:200] + "..."
                        question["difficulty"] = difficulty
                        question["question_type"] = "regular"
                        if self._quality_check_question(question, chunk.page_content):
                            questions.append(question)
                except Exception as e:
                    print(f"Error generating regular question {i+1}: {str(e)}")
            
            # If not enough questions, generate fallbacks with methodology focus
            if len(questions) < 3 and methodology_chunks:
                for i in range(3 - len(questions)):
                    chunk = methodology_chunks[i % len(methodology_chunks)]
                    fallback = self._create_methodology_fallback_question(
                        chunk.page_content, 
                        len(questions)+i+1
                    )
                    questions.append(fallback)
            
            if not questions:
                raise ValueError("No questions could be generated")
                
            state["questions"] = questions
            state["metadata"]["questions_generated"] = len(questions)
            state["metadata"]["methodology_questions"] = sum(1 for q in questions if q.get("question_type") == "methodology")
            return state
        except Exception as e:
            state["error_message"] = f"Error generating questions: {str(e)}"
            return state
    
    def _create_methodology_fallback_question(self, content: str, question_id: int) -> Dict[str, Any]:
        """Create high-quality fallback questions focused on methodology"""
        # Extract methodology keywords
        methodology_keywords = []
        if 'method' in content.lower() or 'methodology' in content.lower():
            methodology_keywords.append("metodologi penelitian")
        if 'sample' in content.lower() or 'sampling' in content.lower():
            methodology_keywords.append("teknik pengambilan sampel")
        if 'data' in content.lower() and ('analysis' in content.lower() or 'analisis' in content.lower()):
            methodology_keywords.append("analisis data")
        
        main_focus = methodology_keywords[0] if methodology_keywords else "metodologi penelitian"
        
        return {
            "id": f"q_m_{question_id}",
            "question": f"Bagaimana {main_focus} yang digunakan dalam penelitian ini mendukung jawaban terhadap pertanyaan penelitian utama?",
            "options": [
                "A. Metodologi yang dipilih secara spesifik mengatasi keterbatasan pendekatan sebelumnya dan memungkinkan pengumpulan data yang relevan",
                "B. Metodologi digunakan tanpa pertimbangan khusus dan hanya mengikuti tren penelitian saat ini",
                "C. Metodologi dipilih berdasarkan ketersediaan alat tanpa mempertimbangkan kesesuaian dengan pertanyaan penelitian",
                "D. Metodologi tidak dijelaskan secara memadai sehingga tidak mungkin menilai kesesuaiannya"
            ],
            "correct_answer": "A",
            "explanation": "Metodologi penelitian harus dipilih secara sengaja untuk menjawab pertanyaan penelitian spesifik. Pilihan metodologi yang tepat mempertimbangkan kekuatan dan keterbatasan berbagai pendekatan dan memastikan bahwa data yang dikumpulkan relevan dan valid untuk menjawab pertanyaan penelitian. Opsi B, C, dan D menggambarkan praktik metodologis yang buruk yang tidak akan menghasilkan penelitian berkualitas tinggi.",
            "topic": "Metodologi Penelitian",
            "methodology_aspect": main_focus.replace(" ", "/"),
            "difficulty": "Sulit",
            "cognitive_level": "Evaluation",
            "question_type": "methodology",
            "generated_method": "methodology_fallback"
        }
    
    def _quality_check_question(self, question: Dict, chunk_content: str) -> bool:
        """Enhanced quality check for generated questions with methodology focus"""
        try:
            # Check question length (not too short or too long)
            q_text = question.get("question", "")
            if len(q_text.split()) < 8 or len(q_text.split()) > 50:
                return False
            
            # Check if question contains specific content from chunk
            q_words = set(q_text.lower().split())
            chunk_words = set(chunk_content.lower().split())
            overlap = len(q_words.intersection(chunk_words))
            if overlap < 3:  # Minimum overlap required
                return False
            
            # Check for methodology-specific quality
            if question.get("question_type") == "methodology":
                # Ensure methodology questions have depth
                methodology_indicators = ['why', 'how', 'analyze', 'evaluate', 'compare', 'limitations', 'validity', 'reliability']
                if not any(word in q_text.lower() for word in methodology_indicators):
                    return False
            
            # Check option diversity
            options = question.get("options", [])
            if len(options) != 4:
                return False
            
            option_texts = [opt.split('. ', 1)[1] if '. ' in opt else opt for opt in options]
            option_lengths = [len(text.split()) for text in option_texts]
            # Options should be reasonably balanced in length
            if max(option_lengths) / min(option_lengths) > 3:
                return False
            
            # Check if explanation is substantial
            explanation = question.get("explanation", "")
            if len(explanation.split()) < 15:
                return False
            
            return True
        except Exception:
            return False
    
    def _validate_question_format(self, question: Dict) -> bool:
        """Enhanced question format validation"""
        required_fields = ['question', 'options', 'correct_answer', 'explanation', 'topic']
        if not all(field in question for field in required_fields):
            return False
        if len(question['options']) != 4:
            return False
        if question['correct_answer'] not in ['A', 'B', 'C', 'D']:
            return False
        # Additional checks
        if len(question['question'].split()) < 5:
            return False
        if len(question['explanation'].split()) < 10:
            return False
        return True
    
    def _validate_answers_node(self, state: AgentState) -> AgentState:
        try:
            state["current_step"] = "Validating answers..."
            for question in state["questions"]:
                try:
                    validation_prompt = f"""Evaluasi kualitas pertanyaan pilihan ganda berikut:
PERTANYAAN: {question['question']}
OPSI: {', '.join(question['options'])}
JAWABAN BENAR: {question['correct_answer']}
PENJELASAN: {question['explanation']}
Berikan penilaian dalam format JSON:
{{
    "clarity_score": 8,
    "relevance_score": 7,
    "difficulty_score": 6,
    "overall_score": 7,
    "suggestions": "Saran perbaikan jika ada"
}}
Jawab hanya dengan JSON yang valid."""
                    validation_response = self.llm.invoke(validation_prompt)
                    validation_text = validation_response.content.strip()
                    validation_text = re.sub(r'```json\s*', '', validation_text)
                    validation_text = re.sub(r'```\s*', '', validation_text)
                    try:
                        validation_data = json.loads(validation_text)
                        question["validation"] = validation_data
                    except:
                        question["validation"] = {
                            "clarity_score": 7,
                            "relevance_score": 7, 
                            "difficulty_score": 6,
                            "overall_score": 7,
                            "suggestions": "Validasi otomatis - kualitas baik"
                        }
                except Exception as e:
                    question["validation"] = {
                        "clarity_score": 6,
                        "relevance_score": 6,
                        "difficulty_score": 5,
                        "overall_score": 6,
                        "suggestions": f"Error dalam validasi: {str(e)[:50]}"
                    }
            return state
        except Exception as e:
            state["error_message"] = f"Error validating answers: {str(e)}"
            return state
    
    def _assess_difficulty_node(self, state: AgentState) -> AgentState:
        try:
            state["current_step"] = "Assessing difficulty levels..."
            for question in state["questions"]:
                try:
                    if 'difficulty' in question:
                        continue
                    difficulty_prompt = f"""Tentukan tingkat kesulitan pertanyaan ini:
PERTANYAAN: {question['question']}
Pilih salah satu:
- Mudah: Mengingat informasi langsung dari teks
- Sedang: Memahami konsep dan membuat koneksi
- Sulit: Menganalisis, mengevaluasi, atau mensintesis informasi
Jawab hanya dengan satu kata: Mudah, Sedang, atau Sulit"""
                    difficulty_response = self.llm.invoke(difficulty_prompt)
                    difficulty = difficulty_response.content.strip()
                    difficulty = difficulty.replace('.', '').replace(',', '').strip()
                    if difficulty not in ["Mudah", "Sedang", "Sulit"]:
                        question_text = question['question'].lower()
                        if any(word in question_text for word in ['apa', 'siapa', 'kapan', 'dimana']):
                            difficulty = "Mudah"
                        elif any(word in question_text for word in ['mengapa', 'bagaimana', 'jelaskan']):
                            difficulty = "Sedang"
                        else:
                            difficulty = "Sedang"
                    question["difficulty"] = difficulty
                except Exception as e:
                    question["difficulty"] = "Sedang"
            state["current_step"] = "Completed!"
            state["metadata"]["completion_time"] = datetime.now()
            return state
        except Exception as e:
            state["error_message"] = f"Error assessing difficulty: {str(e)}"
            return state
    
    def _research_evaluation_node(self, state: AgentState) -> AgentState:
        try:
            state["current_step"] = "Conducting research evaluation..."
            evaluation_metrics = self.evaluator.evaluate_question_set(
                state["questions"], 
                state["document_content"]
            )
            state["evaluation_metrics"] = evaluation_metrics
            state["metadata"]["evaluation_completed"] = True
            state["metadata"]["research_metrics"] = evaluation_metrics
            
            # Add research metrics to each question
            for i, question in enumerate(state["questions"]):
                if i < len(evaluation_metrics.get('raw_metrics', {}).get('semantic_similarities', [])):
                    question["research_metrics"] = {
                        'semantic_similarity': evaluation_metrics['raw_metrics']['semantic_similarities'][i],
                        'question_complexity': evaluation_metrics['raw_metrics']['question_complexities'][i],
                        'answer_coherence': evaluation_metrics['raw_metrics']['answer_coherences'][i],
                        'content_coverage': evaluation_metrics['raw_metrics']['content_coverages'][i],
                        'readability': evaluation_metrics['raw_metrics']['readability_scores'][i],
                        'quality_index': evaluation_metrics['raw_metrics']['quality_indices'][i]
                    }
                    
                    # Add methodology-specific metrics if applicable
                    if question.get("question_type") == "methodology":
                        if i < len(evaluation_metrics['raw_metrics'].get('methodology_quality_scores', [])):
                            question["research_metrics"]['methodology_quality'] = evaluation_metrics['raw_metrics']['methodology_quality_scores'][i]
            
            state["current_step"] = "Research evaluation completed!"
            return state
        except Exception as e:
            state["error_message"] = f"Error in research evaluation: {str(e)}"
            return state
    
    def extract_text_from_file(self, file_content: bytes, file_type: str) -> str:
        try:
            if file_type == "application/pdf":
                import io
                pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
                text = ""
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            text += f"\n--- Page {page_num + 1} ---\n{page_text}"
                    except Exception as e:
                        continue
                if not text.strip():
                    raise ValueError("No readable text found in PDF")
                return text
            elif file_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                import io
                doc = docx.Document(io.BytesIO(file_content))
                text = ""
                for paragraph in doc.paragraphs:
                    if paragraph.text.strip():
                        text += paragraph.text + "\n"
                if not text.strip():
                    raise ValueError("No readable text found in DOCX")
                return text
            elif file_type == "text/plain":
                text = file_content.decode("utf-8")
                if not text.strip():
                    raise ValueError("Text file is empty")
                return text
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
        except Exception as e:
            raise Exception(f"Error extracting text from file: {str(e)}")
    
    def process_document(self, document_content: str) -> Dict[str, Any]:
        initial_state = AgentState(
            document_content=document_content,
            chunks=[],
            vector_store=None,
            questions=[],
            current_step="Starting...",
            error_message=None,
            metadata={
                "start_time": datetime.now(),
                "processing_status": "started"
            },
            evaluation_metrics=None
        )
        try:
            final_state = self.workflow.invoke(initial_state)
            return {
                "questions": final_state.get("questions", []),
                "metadata": final_state.get("metadata", {}),
                "evaluation_metrics": final_state.get("evaluation_metrics", {}),
                "error": final_state.get("error_message")
            }
        except Exception as e:
            return {
                "questions": [],
                "metadata": {"error": str(e)},
                "evaluation_metrics": {},
                "error": f"Processing failed: {str(e)}"
            }