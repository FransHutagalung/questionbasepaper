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
import nltk
from collections import Counter
from textblob import TextBlob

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

class EnhancedConceptExtractor:
    """Enhanced concept extraction using multiple NLP techniques"""
    def __init__(self):
        self.stop_words = {
            'english': {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 
                       'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 
                       'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
                       'will', 'would', 'could', 'should', 'may', 'might', 'can',
                       'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she',
                       'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'},
            'indonesian': {'yang', 'di', 'ke', 'dari', 'pada', 'dalam', 'untuk', 
                          'dengan', 'oleh', 'adalah', 'dan', 'atau', 'tetapi', 
                          'ini', 'itu', 'saya', 'anda', 'dia', 'kita', 'mereka',
                          'akan', 'sudah', 'telah', 'sedang', 'dapat', 'bisa',
                          'harus', 'perlu', 'juga', 'tidak', 'belum', 'masih'}
        }
        
    def extract_key_concepts(self, text: str, max_concepts: int = 8) -> List[Dict[str, Any]]:
        """Extract key concepts with confidence scores and context"""
        concepts = []
        
        # Method 1: Named Entity Recognition
        concepts.extend(self._extract_named_entities(text))
        
        # Method 2: Technical Terms (capitalized, compound terms)
        concepts.extend(self._extract_technical_terms(text))
        
        # Method 3: Domain-specific Keywords
        concepts.extend(self._extract_domain_keywords(text))
        
        # Method 4: TF-IDF based extraction
        concepts.extend(self._extract_tfidf_terms(text))
        
        # Filter and rank concepts
        filtered_concepts = self._filter_and_rank_concepts(concepts, text)
        
        return filtered_concepts[:max_concepts]
    
    def _extract_named_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract named entities using pattern matching"""
        concepts = []
        
        # Pattern for proper nouns and technical terms
        patterns = [
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',  # Capitalized phrases
            r'\b[A-Z]{2,}\b',  # Acronyms
            r'\b\w+(?:-\w+)+\b',  # Hyphenated terms
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if len(match) > 2 and match.lower() not in self._get_combined_stopwords():
                    concepts.append({
                        'term': match,
                        'type': 'named_entity',
                        'confidence': 0.8,
                        'frequency': text.lower().count(match.lower())
                    })
        
        return concepts
    
    def _extract_technical_terms(self, text: str) -> List[Dict[str, Any]]:
        """Extract technical and domain-specific terms"""
        concepts = []
        
        # Common technical indicators
        technical_indicators = [
            r'\b\w*(?:tion|sion|ment|ness|ity|ism|ogy|ics)\b',  # Technical suffixes
            r'\b(?:sistem|metode|teknik|strategi|konsep|teori|model|framework)\s+\w+\b',  # Indonesian technical terms
            r'\b(?:system|method|technique|strategy|concept|theory|model|framework)\s+\w+\b',  # English technical terms
        ]
        
        for pattern in technical_indicators:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                if len(match) > 4:
                    concepts.append({
                        'term': match,
                        'type': 'technical',
                        'confidence': 0.7,
                        'frequency': text.lower().count(match.lower())
                    })
        
        return concepts
    
    def _extract_domain_keywords(self, text: str) -> List[Dict[str, Any]]:
        """Extract domain-specific keywords"""
        concepts = []
        
        # Split into sentences and find key phrases
        sentences = re.split(r'[.!?]+', text)
        
        for sentence in sentences:
            # Look for definitions or explanations
            if any(indicator in sentence.lower() for indicator in 
                   ['adalah', 'merupakan', 'didefinisikan', 'defined as', 'refers to']):
                
                # Extract the subject being defined
                definition_patterns = [
                    r'(\w+(?:\s+\w+){0,2})\s+(?:adalah|merupakan)',
                    r'(\w+(?:\s+\w+){0,2})\s+(?:is defined as|refers to)',
                ]
                
                for pattern in definition_patterns:
                    matches = re.findall(pattern, sentence, re.IGNORECASE)
                    for match in matches:
                        if len(match.strip()) > 3:
                            concepts.append({
                                'term': match.strip(),
                                'type': 'definition',
                                'confidence': 0.9,
                                'frequency': text.lower().count(match.lower()),
                                'context': sentence[:100]
                            })
        
        return concepts
    
    def _extract_tfidf_terms(self, text: str) -> List[Dict[str, Any]]:
        """Extract important terms using TF-IDF"""
        concepts = []
        
        try:
            # Prepare documents (split by paragraphs)
            paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 50]
            
            if len(paragraphs) < 2:
                paragraphs = [text]  # Use full text if not enough paragraphs
            
            # Create TF-IDF vectorizer
            vectorizer = TfidfVectorizer(
                max_features=50,
                ngram_range=(1, 3),
                stop_words=list(self._get_combined_stopwords()),
                min_df=1,
                token_pattern=r'\b[A-Za-z][A-Za-z\-]*[A-Za-z]\b'
            )
            
            tfidf_matrix = vectorizer.fit_transform(paragraphs)
            feature_names = vectorizer.get_feature_names_out()
            
            # Get average TF-IDF scores
            mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # Sort by scores
            top_indices = np.argsort(mean_scores)[::-1][:15]
            
            for idx in top_indices:
                term = feature_names[idx]
                score = mean_scores[idx]
                
                if score > 0.1 and len(term) > 2:  # Threshold for significance
                    concepts.append({
                        'term': term,
                        'type': 'tfidf',
                        'confidence': min(score * 2, 1.0),  # Normalize confidence
                        'frequency': text.lower().count(term.lower()),
                        'tfidf_score': score
                    })
        
        except Exception as e:
            # Fallback: simple frequency-based extraction
            words = re.findall(r'\b[A-Za-z]{4,}\b', text)
            word_freq = Counter(word.lower() for word in words 
                              if word.lower() not in self._get_combined_stopwords())
            
            for word, freq in word_freq.most_common(10):
                if freq > 2:
                    concepts.append({
                        'term': word,
                        'type': 'frequency',
                        'confidence': min(freq / 10, 1.0),
                        'frequency': freq
                    })
        
        return concepts
    
    def _get_combined_stopwords(self) -> set:
        """Get combined stop words for multiple languages"""
        return self.stop_words['english'].union(self.stop_words['indonesian'])
    
    def _filter_and_rank_concepts(self, concepts: List[Dict], text: str) -> List[Dict[str, Any]]:
        """Filter and rank concepts by relevance and quality"""
        
        # Remove duplicates and very short terms
        seen_terms = set()
        filtered_concepts = []
        
        for concept in concepts:
            term = concept['term'].lower().strip()
            
            # Skip if already seen, too short, or is stop word
            if (term in seen_terms or 
                len(term) < 3 or 
                term in self._get_combined_stopwords() or
                re.match(r'^[^a-zA-Z]*$', term)):  # Skip non-alphabetic terms
                continue
                
            seen_terms.add(term)
            
            # Calculate composite score
            frequency_score = min(concept['frequency'] / 5, 1.0)
            confidence_score = concept['confidence']
            type_bonus = {
                'definition': 0.3,
                'named_entity': 0.2,
                'technical': 0.2,
                'tfidf': 0.1,
                'frequency': 0.0
            }.get(concept['type'], 0.0)
            
            # Length bonus for compound terms
            length_bonus = min(len(concept['term'].split()) * 0.1, 0.3)
            
            composite_score = confidence_score + frequency_score + type_bonus + length_bonus
            concept['composite_score'] = composite_score
            
            # Add context information
            context_sentences = self._find_context_sentences(concept['term'], text)
            concept['context_sentences'] = context_sentences
            
            filtered_concepts.append(concept)
        
        # Sort by composite score
        filtered_concepts.sort(key=lambda x: x['composite_score'], reverse=True)
        
        return filtered_concepts
    
    def _find_context_sentences(self, term: str, text: str, max_sentences: int = 2) -> List[str]:
        """Find sentences containing the term for context"""
        sentences = re.split(r'[.!?]+', text)
        context_sentences = []
        
        for sentence in sentences:
            if term.lower() in sentence.lower() and len(sentence.strip()) > 20:
                context_sentences.append(sentence.strip())
                if len(context_sentences) >= max_sentences:
                    break
        
        return context_sentences

class ImprovedPromptEngine:
    """Significantly improved prompt engineering with better concept understanding"""
    
    def __init__(self, llm):
        self.llm = llm
        self.concept_extractor = EnhancedConceptExtractor()
        
    def generate_context_aware_question(self, chunk_content: str, difficulty_level: str = "Sulit") -> Dict[str, Any]:
        """Generate questions with better context awareness and concept understanding"""
        
        # Extract key concepts with context
        key_concepts = self.concept_extractor.extract_key_concepts(chunk_content, max_concepts=5)
        
        if not key_concepts:
            return self._generate_fallback_question(chunk_content, difficulty_level)
        
        # Select the best concept for question generation
        primary_concept = key_concepts[0]
        supporting_concepts = key_concepts[1:3] if len(key_concepts) > 1 else []
        
        # Build enhanced prompt with concept context
        prompt = self._build_enhanced_prompt(
            chunk_content, 
            primary_concept, 
            supporting_concepts, 
            difficulty_level
        )
        
        try:
            response = self.llm.invoke(prompt)
            response_text = self._clean_response(response.content)
            question_data = json.loads(response_text)
            
            # Validate concept usage
            if self._validate_concept_usage(question_data, primary_concept, chunk_content):
                # Add metadata about concept extraction
                question_data['concept_metadata'] = {
                    'primary_concept': primary_concept,
                    'supporting_concepts': supporting_concepts,
                    'extraction_method': 'enhanced'
                }
                return question_data
            else:
                # Regenerate if concept validation fails
                return self._regenerate_with_better_concept(chunk_content, key_concepts[1:], difficulty_level)
                
        except Exception as e:
            return self._generate_fallback_question(chunk_content, difficulty_level)
    
    def _build_enhanced_prompt(self, content: str, primary_concept: Dict, supporting_concepts: List[Dict], difficulty: str) -> str:
        """Build enhanced prompt with better context understanding"""
        
        # Extract concept context
        concept_term = primary_concept['term']
        concept_context = primary_concept.get('context_sentences', [''])
        concept_frequency = primary_concept.get('frequency', 1)
        
        # Build context explanation
        context_explanation = ""
        if concept_context and concept_context[0]:
            context_explanation = f"\n\nKonteks utama: {concept_context[0][:200]}..."
        
        # Supporting concepts info
        supporting_info = ""
        if supporting_concepts:
            supporting_terms = [c['term'] for c in supporting_concepts]
            supporting_info = f"\n\nKonsep pendukung: {', '.join(supporting_terms[:3])}"
        
        if difficulty == "Sulit":
            return f"""Anda adalah ahli dalam membuat soal analitis tingkat tinggi. Berdasarkan teks berikut, buatlah 1 pertanyaan pilihan ganda yang menguji pemahaman mendalam.

TEKS SUMBER:
{content}

KONSEP UTAMA YANG HARUS DIGUNAKAN: "{concept_term}"
- Muncul {concept_frequency} kali dalam teks
- Jenis konsep: {primary_concept.get('type', 'umum')}
- Confidence score: {primary_concept.get('confidence', 0.5):.2f}{context_explanation}{supporting_info}

INSTRUKSI KETAT:
1. Pertanyaan WAJIB membahas "{concept_term}" secara eksplisit dan akurat
2. Pastikan "{concept_term}" benar-benar ada dan relevan dalam teks sumber
3. Jangan membuat asumsi tentang "{concept_term}" yang tidak ada dalam teks
4. Jika "{concept_term}" adalah akronim atau singkatan, pastikan definisinya ada dalam teks
5. Buat pertanyaan analisis: "Mengapa", "Bagaimana", "Apa dampak", "Bagaimana hubungan"
6. 4 opsi jawaban harus realistis dan menguji pemahaman konsep
7. Penjelasan harus merujuk langsung ke informasi dalam teks

POLA PERTANYAAN YANG DIINGINKAN:
- "Mengapa {concept_term} penting dalam konteks yang dijelaskan dalam teks?"
- "Bagaimana {concept_term} mempengaruhi [aspek lain] berdasarkan teks?"
- "Apa karakteristik utama {concept_term} yang membedakannya berdasarkan penjelasan teks?"

FORMAT JSON (tanpa markdown):
{{
    "question": "Pertanyaan yang secara eksplisit menyebutkan dan membahas '{concept_term}'",
    "options": [
        "A. Jawaban yang benar berdasarkan teks, menyebutkan '{concept_term}' dengan tepat",
        "B. Distractor yang masuk akal tapi salah interpretasi tentang '{concept_term}'", 
        "C. Distractor dengan pemahaman parsial '{concept_term}'",
        "D. Distractor yang salah tapi relevan dengan topik"
    ],
    "correct_answer": "A",
    "explanation": "Penjelasan detail mengapa A benar dengan merujuk informasi spesifik tentang '{concept_term}' dari teks. Jelaskan mengapa opsi lain salah dengan mengacu pada kesalahpahaman tentang '{concept_term}'.",
    "topic": "Analisis {concept_term}",
    "cognitive_level": "Analysis"
}}"""

        elif difficulty == "Sedang":
            return f"""Buat 1 pertanyaan tingkat pemahaman yang menguji konsep "{concept_term}" dari teks berikut.

TEKS SUMBER:
{content}

KONSEP FOKUS: "{concept_term}"{context_explanation}{supporting_info}

INSTRUKSI:
1. Pertanyaan harus secara jelas membahas "{concept_term}"
2. Fokus pada pemahaman dan aplikasi konsep
3. Pastikan "{concept_term}" benar-benar dijelaskan dalam teks
4. Gunakan kata kerja: jelaskan, terapkan, bandingkan, klasifikasikan

FORMAT JSON (tanpa markdown):
{{
    "question": "Berdasarkan teks, bagaimana '{concept_term}' dapat dipahami dalam konteks yang dijelaskan?",
    "options": [
        "A. Penjelasan yang tepat tentang '{concept_term}' berdasarkan teks",
        "B. Penjelasan yang kurang tepat tentang '{concept_term}'",
        "C. Penjelasan yang terlalu umum tentang '{concept_term}'",
        "D. Penjelasan yang salah tentang '{concept_term}'"
    ],
    "correct_answer": "A",
    "explanation": "Penjelasan mengapa A menggambarkan '{concept_term}' dengan tepat berdasarkan informasi dalam teks.",
    "topic": "Pemahaman {concept_term}",
    "cognitive_level": "Comprehension"
}}"""

        else:  # Mudah
            return f"""Buat 1 pertanyaan dasar tentang "{concept_term}" berdasarkan teks.

TEKS: {content[:500]}...

KONSEP: "{concept_term}"{context_explanation}

INSTRUKSI:
1. Pertanyaan langsung tentang "{concept_term}"
2. Fokus pada definisi atau karakteristik dasar
3. Pastikan jawabannya ada dalam teks

FORMAT JSON:
{{
    "question": "Berdasarkan teks, apa yang dimaksud dengan '{concept_term}'?",
    "options": [
        "A. Definisi yang benar tentang '{concept_term}'",
        "B. Definisi yang salah tentang '{concept_term}'", 
        "C. Definisi yang tidak lengkap",
        "D. Definisi yang tidak relevan"
    ],
    "correct_answer": "A",
    "explanation": "Teks menjelaskan bahwa '{concept_term}' adalah...",
    "topic": "{concept_term}",
    "cognitive_level": "Knowledge"
}}"""
    
    def _validate_concept_usage(self, question_data: Dict, primary_concept: Dict, chunk_content: str) -> bool:
        """Validate that the concept is used correctly in the question"""
        concept_term = primary_concept['term'].lower()
        question_text = question_data.get('question', '').lower()
        
        # Check if concept is mentioned in question
        if concept_term not in question_text:
            return False
        
        # Check if concept actually exists in the source text
        if concept_term not in chunk_content.lower():
            return False
        
        # Additional validation: check if the question makes sense
        options = question_data.get('options', [])
        if len(options) != 4:
            return False
        
        # Check if options refer to the concept meaningfully
        option_text = ' '.join(options).lower()
        if concept_term not in option_text:
            return False
        
        return True
    
    def _regenerate_with_better_concept(self, chunk_content: str, remaining_concepts: List[Dict], difficulty: str) -> Dict[str, Any]:
        """Regenerate question with a different concept if validation fails"""
        if not remaining_concepts:
            return self._generate_fallback_question(chunk_content, difficulty)
        
        # Try the next best concept
        next_concept = remaining_concepts[0]
        supporting_concepts = remaining_concepts[1:2] if len(remaining_concepts) > 1 else []
        
        prompt = self._build_enhanced_prompt(chunk_content, next_concept, supporting_concepts, difficulty)
        
        try:
            response = self.llm.invoke(prompt)
            response_text = self._clean_response(response.content)
            question_data = json.loads(response_text)
            
            if self._validate_concept_usage(question_data, next_concept, chunk_content):
                question_data['concept_metadata'] = {
                    'primary_concept': next_concept,
                    'supporting_concepts': supporting_concepts,
                    'extraction_method': 'regenerated'
                }
                return question_data
            else:
                return self._generate_fallback_question(chunk_content, difficulty)
                
        except Exception:
            return self._generate_fallback_question(chunk_content, difficulty)
    
    def _generate_fallback_question(self, content: str, difficulty: str) -> Dict[str, Any]:
        """Generate a safe fallback question when concept extraction fails"""
        
        # Simple content-based fallback
        sentences = [s.strip() for s in content.split('.') if len(s.strip()) > 30]
        key_sentence = sentences[0] if sentences else content[:200]
        
        # Extract the main topic from the first sentence
        words = re.findall(r'\b[A-Z][a-z]+\b', key_sentence)
        main_topic = words[0] if words else "konsep"
        
        return {
            "question": f"Berdasarkan teks, manakah pernyataan yang paling tepat mengenai topik utama yang dibahas?",
            "options": [
                "A. Teks membahas konsep yang memiliki implementasi praktis dan teoretis yang jelas",
                "B. Teks hanya membahas teori tanpa memberikan contoh aplikasi praktis",
                "C. Teks mengkritik konsep yang dibahas tanpa memberikan alternatif solusi",
                "D. Teks membahas konsep yang sudah usang dan tidak relevan dengan perkembangan saat ini"
            ],
            "correct_answer": "A",
            "explanation": f"Berdasarkan analisis teks, pembahasan topik dilakukan secara komprehensif dengan menjelaskan aspek teoritis dan memberikan konteks implementasi praktis. Hal ini terlihat dari cara penulis menyajikan informasi secara terstruktur dan menyeluruh.",
            "topic": "Analisis Konten",
            "cognitive_level": "Comprehension",
            "generated_method": "fallback",
            "source_chunk": content[:100] + "..."
        }
    
    def _clean_response(self, response_text: str) -> str:
        """Clean LLM response to extract valid JSON"""
        response_text = re.sub(r'```json\s*', '', response_text)
        response_text = re.sub(r'```\s*', '', response_text)
        response_text = response_text.strip()
        return response_text

class DocumentQASystem:
    """Enhanced QA system with better concept understanding"""
    
    def __init__(self, gemini_api_key: str):
        self.gemini_api_key = gemini_api_key
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=gemini_api_key,
            temperature=0.2,  # Lower temperature for more consistency
            convert_system_message_to_human=True
        )
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=gemini_api_key
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,  # Smaller chunks for better concept extraction
            chunk_overlap=300,
            length_function=len,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        self.vector_store = None
        self.workflow = self._create_workflow()
        self.evaluator = ResearchEvaluator()
        self.prompt_engine = ImprovedPromptEngine(self.llm)  # Use improved engine
        
        # Enhanced quality systems
        self.quality_optimizer = QualityIndexOptimizer()
        self.chunk_predictor = ChunkQualityPredictor()
    
    def _create_workflow(self) -> StateGraph:
        """Create enhanced workflow"""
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
    
    def _generate_enhanced_questions_node(self, state: AgentState) -> AgentState:
        """Enhanced question generation with better concept awareness"""
        try:
            state["current_step"] = "Generating high-quality questions with concept awareness..."
            questions = []
            selected_chunks = self.chunk_predictor.select_best_chunks(state["chunks"], max_chunks=8)
            
            # Define difficulty distribution
            difficulty_levels = ["Sulit", "Sulit", "Sulit", "Sedang", "Sedang", "Sedang", "Mudah", "Sulit"]
            
            for i, (chunk, difficulty) in enumerate(zip(selected_chunks, difficulty_levels)):
                try:
                    # Use improved prompt engine with concept extraction
                    question = self.prompt_engine.generate_context_aware_question(
                        chunk.page_content, 
                        difficulty_level=difficulty
                    )
                    
                    if self._validate_question_format(question):
                        question["id"] = f"q_{i+1}"
                        question["source_chunk"] = chunk.page_content[:200] + "..."
                        question["difficulty"] = difficulty
                        
                        # Enhanced quality check with concept validation
                        if self._enhanced_quality_check(question, chunk.page_content):
                            questions.append(question)
                        else:
                            # Generate improved fallback if quality check fails
                            fallback = self._create_content_aware_fallback(chunk.page_content, i+1, difficulty)
                            questions.append(fallback)
                    else:
                        fallback = self._create_content_aware_fallback(chunk.page_content, i+1, difficulty)
                        questions.append(fallback)
                        
                except Exception as e:
                    print(f"Error generating question {i+1}: {str(e)}")
                    fallback = self._create_content_aware_fallback(chunk.page_content, i+1, difficulty)
                    questions.append(fallback)
                    continue
            
            if not questions:
                raise ValueError("No questions could be generated")
                
            state["questions"] = questions
            state["metadata"]["questions_generated"] = len(questions)
            return state
            
        except Exception as e:
            state["error_message"] = f"Error generating questions: {str(e)}"
            return state
    
    def _enhanced_quality_check(self, question: Dict, chunk_content: str) -> bool:
        """Enhanced quality check with concept validation"""
        try:
            # Basic format check
            if not self._validate_question_format(question):
                return False
            
                            # Check if concept metadata exists and is valid
            concept_meta = question.get('concept_metadata', {})
            if concept_meta:
                primary_concept = concept_meta.get('primary_concept', {})
                concept_term = primary_concept.get('term', '').lower()
                
                # Validate concept exists in both question and source
                question_text = question.get('question', '').lower()
                if concept_term not in question_text or concept_term not in chunk_content.lower():
                    return False
                
                # Check concept frequency and relevance
                concept_freq = chunk_content.lower().count(concept_term)
                if concept_freq == 0:
                    return False
            
            # Check question complexity and relevance
            q_text = question.get('question', '')
            if len(q_text.split()) < 10 or len(q_text.split()) > 60:
                return False
            
            # Validate options quality
            options = question.get('options', [])
            if len(options) != 4:
                return False
            
            # Check option diversity and balance
            option_texts = [opt.split('. ', 1)[1] if '. ' in opt else opt for opt in options]
            option_lengths = [len(text.split()) for text in option_texts]
            
            # Options shouldn't be too imbalanced in length
            if max(option_lengths) / min(option_lengths) > 4:
                return False
            
            # Check explanation quality
            explanation = question.get('explanation', '')
            if len(explanation.split()) < 20:
                return False
            
            return True
            
        except Exception:
            return False
    
    def _create_content_aware_fallback(self, content: str, question_id: int, difficulty: str) -> Dict[str, Any]:
        """Create content-aware fallback questions with better concept extraction"""
        
        # Use concept extractor for better fallback
        concept_extractor = EnhancedConceptExtractor()
        concepts = concept_extractor.extract_key_concepts(content, max_concepts=3)
        
        if concepts:
            main_concept = concepts[0]['term']
            context_info = concepts[0].get('context_sentences', [''])[0] if concepts[0].get('context_sentences') else ''
        else:
            # Last resort: extract from first meaningful sentence
            sentences = [s.strip() for s in content.split('.') if len(s.strip()) > 30]
            if sentences:
                first_sentence = sentences[0]
                # Try to find a meaningful noun phrase
                meaningful_terms = re.findall(r'\b[A-Z][a-z]+(?:\s+[a-z]+){0,2}\b', first_sentence)
                main_concept = meaningful_terms[0] if meaningful_terms else "konsep utama"
                context_info = first_sentence[:150]
            else:
                main_concept = "topik yang dibahas"
                context_info = content[:150]
        
        if difficulty == "Sulit":
            question_text = f"Berdasarkan analisis teks, bagaimana {main_concept} berperan dalam konteks yang dijelaskan dan apa implikasinya?"
            options = [
                f"A. {main_concept} memiliki peran strategis yang mempengaruhi berbagai aspek sistem secara terintegrasi",
                f"B. {main_concept} hanya berperan sebagai komponen pendukung tanpa dampak signifikan",
                f"C. {main_concept} menciptakan hambatan dalam sistem yang memerlukan solusi tambahan",
                f"D. {main_concept} merupakan elemen opsional yang dapat diabaikan dalam implementasi"
            ]
            explanation = f"Berdasarkan konteks '{context_info[:100]}...', {main_concept} menunjukkan peran strategis yang terintegrasi dalam sistem (A). Opsi B salah karena mengabaikan kompleksitas peran yang dijelaskan. Opsi C dan D tidak didukung oleh informasi dalam teks yang menunjukkan pentingnya {main_concept}."
            
        elif difficulty == "Sedang":
            question_text = f"Berdasarkan teks, apa karakteristik utama {main_concept} yang dapat dipahami dari penjelasan yang diberikan?"
            options = [
                f"A. {main_concept} memiliki karakteristik yang mendukung tujuan utama yang dijelaskan dalam teks",
                f"B. {main_concept} memiliki karakteristik yang bertentangan dengan tujuan yang dijelaskan",
                f"C. {main_concept} tidak memiliki karakteristik khusus yang dapat diidentifikasi",
                f"D. {main_concept} memiliki karakteristik yang hanya relevan dalam kondisi tertentu"
            ]
            explanation = f"Teks menjelaskan bahwa {main_concept} memiliki karakteristik yang mendukung pencapaian tujuan (A). Hal ini terlihat dari konteks pembahasan yang menunjukkan peran positif dan relevansi {main_concept} dalam sistem yang dijelaskan."
            
        else:  # Mudah
            question_text = f"Berdasarkan teks, manakah pernyataan yang tepat mengenai {main_concept}?"
            options = [
                f"A. {main_concept} merupakan bagian penting dari topik yang dibahas dalam teks",
                f"B. {main_concept} tidak dibahas secara detail dalam teks",
                f"C. {main_concept} hanya disebutkan sepintas tanpa penjelasan",
                f"D. {main_concept} merupakan contoh yang tidak relevan dengan topik utama"
            ]
            explanation = f"Teks membahas {main_concept} sebagai bagian penting dari topik utama (A), terlihat dari konteks pembahasan dan frekuensi kemunculannya dalam teks."
        
        return {
            "id": f"q_{question_id}",
            "question": question_text,
            "options": options,
            "correct_answer": "A",
            "explanation": explanation,
            "topic": f"Analisis {main_concept}",
            "difficulty": difficulty,
            "cognitive_level": "Analysis" if difficulty == "Sulit" else ("Application" if difficulty == "Sedang" else "Comprehension"),
            "generated_method": "content_aware_fallback",
            "source_chunk": content[:200] + "...",
            "concept_metadata": {
                "primary_concept": {"term": main_concept, "confidence": 0.6},
                "extraction_method": "fallback_extraction"
            }
        }
    
    def _validate_question_format(self, question: Dict) -> bool:
        """Enhanced question format validation"""
        required_fields = ['question', 'options', 'correct_answer', 'explanation', 'topic']
        if not all(field in question for field in required_fields):
            return False
            
        if len(question['options']) != 4:
            return False
            
        if question['correct_answer'] not in ['A', 'B', 'C', 'D']:
            return False
            
        # Additional quality checks
        if len(question['question'].split()) < 8:
            return False
            
        if len(question['explanation'].split()) < 15:
            return False
            
        # Check for empty or placeholder content
        if any(field in str(question).lower() for field in ['[konsep]', '[topik]', 'xxx', '...']):
            return False
            
        return True
    
    # Include all other methods from the original system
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
    
    def _validate_answers_node(self, state: AgentState) -> AgentState:
        try:
            state["current_step"] = "Validating answers..."
            for question in state["questions"]:
                try:
                    # Enhanced validation with concept awareness
                    concept_info = ""
                    if 'concept_metadata' in question:
                        primary_concept = question['concept_metadata'].get('primary_concept', {})
                        concept_info = f"Konsep utama: {primary_concept.get('term', 'N/A')}"
                    
                    validation_prompt = f"""Evaluasi kualitas pertanyaan pilihan ganda berikut:
PERTANYAAN: {question['question']}
OPSI: {', '.join(question['options'])}
JAWABAN BENAR: {question['correct_answer']}
PENJELASAN: {question['explanation']}
{concept_info}

Berikan penilaian dalam format JSON:
{{
    "clarity_score": 8,
    "relevance_score": 7,
    "difficulty_score": 6,
    "concept_accuracy": 8,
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
                            "concept_accuracy": 7,
                            "overall_score": 7,
                            "suggestions": "Validasi otomatis - kualitas baik"
                        }
                except Exception as e:
                    question["validation"] = {
                        "clarity_score": 6,
                        "relevance_score": 6,
                        "difficulty_score": 5,
                        "concept_accuracy": 6,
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


# Keep the existing classes that are still needed
class ResearchEvaluator:
    """Research-focused evaluation system for question quality assessment"""
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        self.stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being' , 'di' , 'kepada'}
    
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
            complex_words = ['why', 'how', 'analyze', 'evaluate', 'compare', 'synthesize', 'mengapa', 'bagaimana', 'analisis', 'evaluasi']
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
        """Comprehensive evaluation of entire question set"""
        if not questions:
            return self._empty_evaluation()
        
        metrics = {
            'semantic_similarities': [],
            'question_complexities': [],
            'answer_coherences': [],
            'content_coverages': [],
            'readability_scores': [],
            'difficulty_distribution': {},
            'topic_distribution': {}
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
            'overall_system_performance': safe_mean(quality_scores),
            'system_reliability': max(0.0, 1.0 - (safe_stdev(quality_scores) / safe_mean(quality_scores) if safe_mean(quality_scores) > 0 else 0)),
            'raw_metrics': {
                'semantic_similarities': semantic_scores,
                'question_complexities': complexity_scores,
                'answer_coherences': coherence_scores,
                'content_coverages': coverage_scores,
                'readability_scores': readability_scores,
                'quality_indices': quality_scores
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
            'overall_system_performance': 0.0,
            'system_reliability': 0.0,
            'raw_metrics': {}
        }


class QualityIndexOptimizer:
    def __init__(self):
        self.weights = np.array([0.25 , 0.20 , 0.25 , 0.20 , 0.10])
        self.history = []
        
    def train(self , x , y) :
        model = LinearRegression(fit_intercept=False)
        model.fit(x,y)
        
        self.weights = model.coef_ / np.sum(model.coef_)
        return self.weights
    
    def optimize_from_session(self, session_data):
        x = [] 
        y = []
        
        for session in session_data :
            for i , q in enumerate(session['questions']) :
                if "expert_rating" in q : 
                     metrics = q["research_metrics"]
                     x.append([
                         metrics["semantic_similarity"],
                         metrics["question_complexity"],
                         metrics["answer_coherence"],
                         metrics["content_coverage"],
                         metrics["readability"]
                     ])
                     y.append(q["expert_rating"] / 10)
                     
        
        if len(x) > 5 : 
            return self.train(np.array(x) , np.array(y))
        
        return self.weights
    
    
    def calculate_optimized_quality(self , metrics) : 
        features = np.array([
            metrics["semantic_similarity"],
            metrics["question_complexity"],
            metrics["answer_coherence"],
            metrics["content_coverage"],
            metrics["readability"]
        ])
        
        return float(np.dot(features , self.weights))

 

class ResearchEvaluator:
    """Research-focused evaluation system for question quality assessment"""
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        self.stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being' , 'di' , 'kepada'}
    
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
            complex_words = ['why', 'how', 'analyze', 'evaluate', 'compare', 'synthesize']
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
        """Comprehensive evaluation of entire question set"""
        if not questions:
            return self._empty_evaluation()
        
        metrics = {
            'semantic_similarities': [],
            'question_complexities': [],
            'answer_coherences': [],
            'content_coverages': [],
            'readability_scores': [],
            'difficulty_distribution': {},
            'topic_distribution': {}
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
            'overall_system_performance': safe_mean(quality_scores),
            'system_reliability': max(0.0, 1.0 - (safe_stdev(quality_scores) / safe_mean(quality_scores) if safe_mean(quality_scores) > 0 else 0)),
            'raw_metrics': {
                'semantic_similarities': semantic_scores,
                'question_complexities': complexity_scores,
                'answer_coherences': coherence_scores,
                'content_coverages': coverage_scores,
                'readability_scores': readability_scores,
                'quality_indices': quality_scores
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
            'overall_system_performance': 0.0,
            'system_reliability': 0.0,
            'raw_metrics': {}
        }



 
 
class ChunkQualityPredictor:
    """Enhanced chunk selection with better quality prediction"""
    def __init__(self):
        self.model = None
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.is_trained = False
        
    def select_best_chunks(self, chunks, max_chunks=6):
        """Enhanced chunk selection algorithm"""
        if len(chunks) <= max_chunks:
            return chunks
            
        scored_chunks = []
        for chunk in chunks:
            content = chunk.page_content
            score = self._calculate_enhanced_score(content)
            scored_chunks.append((score, chunk))
        
        scored_chunks.sort(reverse=True, key=lambda x: x[0])
        return [chunk for score, chunk in scored_chunks[:max_chunks]]
    
    def _calculate_enhanced_score(self, content: str) -> float:
        """Enhanced scoring algorithm for chunk quality"""
        score = 0
        
        word_count = len(content.split())
        if 200 <= word_count <= 800:
            score += 3
        elif word_count < 200:
            score += 1
        else:
            score += 2
        
        question_indicators = ['why', 'how', 'what', 'analyze', 'evaluate', 'compare', 'contrast', 'implement']
        score += sum(2 for word in question_indicators if word.lower() in content.lower())
        
        example_indicators = ['example', 'case', 'instance', 'such as', 'for example', 'contoh', 'misalnya']
        score += sum(1.5 for phrase in example_indicators if phrase.lower() in content.lower())
        
        technical_indicators = ['method', 'approach', 'technique', 'strategy', 'framework', 'model']
        score += sum(1 for word in technical_indicators if word.lower() in content.lower())
        

        sentences = content.split('.')
        complex_sentences = [s for s in sentences if len(s.split()) > 15]
        score += len(complex_sentences) * 0.5
        
        numbers = re.findall(r'\d+', content)
        score += min(len(numbers) * 0.3, 2)
        
        return score
    
    
class QualityIndexOptimizer:
    def __init__(self):
        self.weights = np.array([0.25 , 0.20 , 0.25 , 0.20 , 0.10])
        self.history = []
        
    def train(self , x , y) :
        model = LinearRegression(fit_intercept=False)
        model.fit(x,y)
        
        self.weights = model.coef_ / np.sum(model.coef_)
        return self.weights
    
    def optimize_from_session(self, session_data):
        x = [] 
        y = []
        
        for session in session_data :
            for i , q in enumerate(session['questions']) :
                if "expert_rating" in q : 
                     metrics = q["research_metrics"]
                     x.append([
                         metrics["semantic_similarity"],
                         metrics["question_complexity"],
                         metrics["answer_coherence"],
                         metrics["content_coverage"],
                         metrics["readability"]
                     ])
                     y.append(q["expert_rating"] / 10)
                     
        
        if len(x) > 5 : 
            return self.train(np.array(x) , np.array(y))
        
        return self.weights
    
    
    def calculate_optimized_quality(self , metrics) : 
        features = np.array([
            metrics["semantic_similarity"],
            metrics["question_complexity"],
            metrics["answer_coherence"],
            metrics["content_coverage"],
            metrics["readability"]
        ])
        
        return float(np.dot(features , self.weights))
 
class QuestionFeedbackSystem:
    """Sistem umpan balik berbasis reinforcement learning"""
    def __init__(self, llm):
        self.llm = llm
        self.quality_history = []
        self.quality_threshold = 0.7  # Threshold untuk soal "baik"
        
    def generate_improved_question(self, chunk_content, current_question=None):
        """Hasilkan soal yang ditingkatkan berdasarkan umpan balik kualitas"""
        if current_question:
            # Hitung kualitas soal saat ini
            quality_score = self._calculate_quality(current_question, chunk_content)
            self.quality_history.append(quality_score)
            
            if quality_score < self.quality_threshold:
                # Berikan umpan balik spesifik untuk perbaikan
                return self._generate_with_feedback(chunk_content, current_question, quality_score)
        
        # Jika tidak ada soal saat ini atau kualitasnya sudah baik
        return self._generate_initial_question(chunk_content)
    
    def _calculate_quality(self, question, chunk_content):
        """Hitung kualitas soal (bisa menggunakan ResearchEvaluator)"""
        evaluator = ResearchEvaluator()
        return evaluator.evaluate_semantic_similarity(question["question"], chunk_content)
    
    def _generate_with_feedback(self, chunk_content, current_question, quality_score):
        """Hasilkan soal yang ditingkatkan dengan umpan balik spesifik"""
        # Analisis kelemahan berdasarkan metrik
        feedback = self._analyze_weaknesses(current_question, chunk_content)
        
        prompt = f"""Kamu adalah ahli pembuatan soal edukatif. 
        Berikut teks sumber:
        {chunk_content}
        
        Soal sebelumnya:
        Pertanyaan: {current_question['question']}
        Opsi: {', '.join(current_question['options'])}
        Jawaban Benar: {current_question['correct_answer']}
        Penjelasan: {current_question['explanation']}
        
        Analisis kualitas:
        {feedback}
        
        Tugas:
        1. Perbaiki soal berdasarkan analisis di atas
        2. Pastikan soal menguji pemahaman konsep, bukan hanya mengingat fakta
        3. Buat 4 opsi jawaban yang masuk akal dengan hanya 1 jawaban benar
        4. Berikan penjelasan yang mendidik
        
        Format JSON:
        {{
            "question": "...",
            "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
            "correct_answer": "...",
            "explanation": "...",
            "topic": "...",
            "improvement_note": "Perbaikan yang dilakukan"
        }}"""
        
        try:
            response = self.llm.invoke(prompt)
            response_text = self._clean_response(response.content)
            return json.loads(response_text)
        except:
            return current_question  # Kembalikan soal asli jika gagal
    
    def _analyze_weaknesses(self, question, chunk_content):
        """Analisis kelemahan spesifik soal"""
        evaluator = ResearchEvaluator()
        sem_sim = evaluator.evaluate_semantic_similarity(question["question"], chunk_content)
        complexity = evaluator.calculate_question_complexity(question["question"])
        coherence = evaluator.evaluate_answer_coherence(question["explanation"], question["correct_answer"])
        coverage = evaluator.calculate_content_coverage(question["question"], chunk_content)
        
        feedback = []
        if sem_sim < 0.6:
            feedback.append("- Pertanyaan kurang terkait dengan konten teks sumber")
        if complexity < 0.5:
            feedback.append("- Pertanyaan terlalu sederhana, kurang menguji pemahaman konsep")
        if coherence < 0.7:
            feedback.append("- Penjelasan kurang menjelaskan mengapa jawaban benar dan opsi lain salah")
        if coverage < 0.6:
            feedback.append("- Pertanyaan hanya mencakup sebagian kecil dari konten")
            
        return "\n".join(feedback) if feedback else "Soal sudah berkualitas baik"
    