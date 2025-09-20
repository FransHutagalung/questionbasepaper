# import os
# import json
# import uuid
# from datetime import datetime
# from fastapi import FastAPI, Request, UploadFile, File, HTTPException
# from fastapi.responses import HTMLResponse, JSONResponse
# from fastapi.staticfiles import StaticFiles
# from fastapi.templating import Jinja2Templates
# from pydantic import BaseModel
# from typing import Dict, List, Optional
# import logging
# from pathlib import Path

# # Import your enhanced QA system
# from .qa_system import DocumentQASystem

# # Setup logging
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# app = FastAPI(
#     title="AI Question Generator - Research Edition",
#     description="Advanced Analytics for Question Generation Research"
# )



# templates_dir = Path(__file__).resolve().parent / "templates"


# BASE_DIR = Path(__file__).resolve().parent.parent  # naik ke project root
# static_dir = BASE_DIR / "static"
# app.mount("/static", StaticFiles(directory=static_dir), name="static")


# templates = Jinja2Templates(directory=str(templates_dir))


# # Global variables
# qa_system = None
# session_data = {}
# practice_sessions = {}

# class DocumentProcessRequest(BaseModel):
#     document_content: str

# class PracticeSession:
#     def __init__(self, session_id: str, questions: List[Dict]):
#         self.session_id = session_id
#         self.questions = questions
#         self.current_question = 0
#         self.score = 0
#         self.answers = []
#         self.start_time = datetime.now()
    
#     def submit_answer(self, selected_option: str) -> Dict:
#         if self.current_question >= len(self.questions):
#             raise ValueError("No more questions available")
        
#         current_q = self.questions[self.current_question]
#         correct_answer = current_q["correct_answer"]
#         is_correct = selected_option == correct_answer
        
#         # Record answer
#         answer_record = {
#             "question": current_q["question"],
#             "selected": selected_option,
#             "correct": correct_answer,
#             "is_correct": is_correct,
#             "difficulty": current_q.get("difficulty", "Unknown"),
#             "explanation": current_q.get("explanation", "")
#         }
        
#         if 'research_metrics' in current_q:
#             answer_record['quality_index'] = current_q['research_metrics'].get('quality_index', 0)
        
#         self.answers.append(answer_record)
        
#         if is_correct:
#             self.score += 1
        
#         # Move to next question
#         self.current_question += 1
        
#         return {
#             "is_correct": is_correct,
#             "correct_answer": correct_answer,
#             "explanation": current_q.get("explanation", ""),
#             "current_question": self.current_question,
#             "total_questions": len(self.questions),
#             "score": self.score
#         }
    
#     def get_results(self) -> Dict:
#         total = len(self.questions)
#         percentage = (self.score / total * 100) if total > 0 else 0
        
#         return {
#             "score": self.score,
#             "total": total,
#             "percentage": percentage,
#             "answers": self.answers,
#             "completion_time": datetime.now(),
#             "duration": (datetime.now() - self.start_time).total_seconds()
#         }

# @app.on_event("startup")
# async def startup_event():
#     global qa_system
#     gemini_api_key = os.getenv("GEMINI_API_KEY")
#     if not gemini_api_key:
#         logger.error("GEMINI_API_KEY environment variable not set")
#         raise RuntimeError("GEMINI_API_KEY environment variable not set")
#     qa_system = DocumentQASystem(gemini_api_key)
#     logger.info("Enhanced QA System initialized successfully")

# @app.get("/", response_class=HTMLResponse)
# async def home(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})

# @app.post("/upload")
# async def upload_file(file: UploadFile = File(...)):
#     try:
#         # Check file size (max 10MB)
#         file_content = await file.read()
#         if len(file_content) > 10 * 1024 * 1024:
#             raise HTTPException(status_code=400, detail="File too large! Maximum 10MB.")
        
#         # Extract text from file
#         document_content = qa_system.extract_text_from_file(file_content, file.content_type)
        
#         # Calculate statistics
#         word_count = len(document_content.split())
#         char_count = len(document_content)
        
#         # Generate a session ID
#         session_id = str(uuid.uuid4())
        
#         # Store document content in session data
#         session_data[session_id] = {
#             "document_content": document_content,
#             "file_name": file.filename,
#             "word_count": word_count,
#             "char_count": char_count,
#             "upload_time": datetime.now()
#         }
        
#         return JSONResponse({
#             "session_id": session_id,
#             "word_count": word_count,
#             "char_count": char_count,
#             "preview": document_content[:500] + "..." if len(document_content) > 500 else document_content
#         })
    
#     except Exception as e:
#         logger.error(f"Error processing file: {str(e)}")
#         raise HTTPException(status_code=400, detail=str(e))

# @app.post("/process")
# async def process_document(request: Request):
#     try:
#         data = await request.json()
#         session_id = data.get("session_id")
        
#         if not session_id or session_id not in session_data:
#             raise HTTPException(status_code=400, detail="Invalid session ID")
        
#         document_content = session_data[session_id]["document_content"]
        
#         # Process the document with enhanced system
#         result = qa_system.process_document(document_content)
        
#         if result.get('error'):
#             logger.error(f"Error processing document: {result['error']}")
#             return JSONResponse({
#                 "status": "error",
#                 "message": result['error']
#             })
        
#         # Store questions and metrics in session data
#         session_data[session_id]["questions"] = result["questions"]
#         session_data[session_id]["evaluation_metrics"] = result["evaluation_metrics"]
#         session_data[session_id]["processing_time"] = datetime.now()
        
#         # Enhanced response with better metadata
#         return JSONResponse({
#             "status": "success",
#             "questions": result["questions"],
#             "evaluation_metrics": result["evaluation_metrics"],
#             "metadata": {
#                 "questions_generated": len(result["questions"]),
#                 "chunk_count": result["metadata"].get("chunk_count", 0),
#                 "processing_time": result["metadata"].get("processing_time", "N/A"),
#                 "average_quality": result["evaluation_metrics"].get("mean_quality_index", 0),
#                 "system_performance": result["evaluation_metrics"].get("overall_system_performance", 0)
#             }
#         })
    
#     except Exception as e:
#         logger.exception("Error in process_document")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.get("/session/{session_id}")
# async def get_session_data(session_id: str):
#     if session_id not in session_data:
#         raise HTTPException(status_code=404, detail="Session not found")
    
#     return JSONResponse(session_data[session_id])

# @app.post("/export/json")
# async def export_json(request: Request):
#     try:
#         data = await request.json()
#         session_id = data.get("session_id")
        
#         if not session_id or session_id not in session_data:
#             raise HTTPException(status_code=400, detail="Invalid session ID")
        
#         questions = session_data[session_id].get("questions", [])
        
#         if not questions:
#             raise HTTPException(status_code=400, detail="No questions to export")
        
#         # Enhanced JSON export with metadata
#         export_data = {
#             "metadata": {
#                 "export_time": datetime.now().isoformat(),
#                 "session_id": session_id,
#                 "file_name": session_data[session_id].get("file_name", "unknown"),
#                 "total_questions": len(questions),
#                 "evaluation_metrics": session_data[session_id].get("evaluation_metrics", {})
#             },
#             "questions": questions
#         }
        
#         json_content = json.dumps(export_data, indent=2, ensure_ascii=False)
        
#         return JSONResponse({
#             "filename": f"enhanced_questions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
#             "content": json_content
#         })
    
#     except Exception as e:
#         logger.exception("Error exporting JSON")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/export/csv")
# async def export_csv(request: Request):
#     try:
#         data = await request.json()
#         session_id = data.get("session_id")
        
#         if not session_id or session_id not in session_data:
#             raise HTTPException(status_code=400, detail="Invalid session ID")
        
#         questions = session_data[session_id].get("questions", [])
        
#         if not questions:
#             raise HTTPException(status_code=400, detail="No questions to export")
        
#         # Enhanced CSV export with more research metrics
#         csv_lines = [
#             "Question_ID,Question,Difficulty,Topic,Cognitive_Level,Semantic_Similarity,Question_Complexity,Answer_Coherence,Content_Coverage,Readability,Quality_Index,Generated_Method"
#         ]
        
#         for i, q in enumerate(questions):
#             question_text = q['question'].replace(',', ';').replace('\n', ' ')[:100]
#             rm = q.get('research_metrics', {})
            
#             csv_lines.append(
#                 f"Q{i+1},\"{question_text}\",{q.get('difficulty', 'Unknown')},"
#                 f"{q.get('topic', 'General')},{q.get('cognitive_level', 'N/A')},"
#                 f"{rm.get('semantic_similarity', 0):.3f},"
#                 f"{rm.get('question_complexity', 0):.3f},"
#                 f"{rm.get('answer_coherence', 0):.3f},"
#                 f"{rm.get('content_coverage', 0):.3f},"
#                 f"{rm.get('readability', 0):.3f},"
#                 f"{rm.get('quality_index', 0):.3f},"
#                 f"{q.get('generated_method', 'standard')}"
#             )
        
#         csv_content = "\n".join(csv_lines)
        
#         return JSONResponse({
#             "filename": f"enhanced_research_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
#             "content": csv_content
#         })
    
#     except Exception as e:
#         logger.exception("Error exporting CSV")
#         raise HTTPException(status_code=500, detail=str(e))

# # Enhanced Practice Mode Endpoints
# @app.post("/practice/start")
# async def start_practice(request: Request):
#     try:
#         data = await request.json()
#         session_id = data.get("session_id")
        
#         if not session_id or session_id not in session_data:
#             raise HTTPException(status_code=400, detail="Invalid session ID")
        
#         questions = session_data[session_id].get("questions", [])
        
#         if not questions:
#             raise HTTPException(status_code=400, detail="No questions available for practice")
        
#         # Create new practice session
#         practice_id = str(uuid.uuid4())
#         practice_session = PracticeSession(session_id, questions)
#         practice_sessions[practice_id] = practice_session
        
#         logger.info(f"Started practice session {practice_id} with {len(questions)} questions")
        
#         return JSONResponse({
#             "practice_id": practice_id,
#             "total_questions": len(questions),
#             "session_info": {
#                 "start_time": practice_session.start_time.isoformat(),
#                 "questions_available": len(questions)
#             }
#         })
    
#     except Exception as e:
#         logger.exception("Error starting practice")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/practice/submit")
# async def submit_answer(request: Request):
#     try:
#         data = await request.json()
#         practice_id = data.get("practice_id")
#         selected_option = data.get("selected_option")
        
#         if not practice_id or practice_id not in practice_sessions:
#             raise HTTPException(status_code=400, detail="Invalid practice session")
        
#         practice_session = practice_sessions[practice_id]
        
#         if practice_session.current_question >= len(practice_session.questions):
#             raise HTTPException(status_code=400, detail="Practice session already completed")
        
#         if not selected_option:
#             raise HTTPException(status_code=400, detail="No answer selected")
        
#         # Submit answer and get result
#         result = practice_session.submit_answer(selected_option)
        
#         logger.info(f"Answer submitted for practice {practice_id}: {selected_option} ({'correct' if result['is_correct'] else 'incorrect'})")
        
#         return JSONResponse(result)
    
#     except ValueError as ve:
#         raise HTTPException(status_code=400, detail=str(ve))
#     except Exception as e:
#         logger.exception("Error submitting answer")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.get("/practice/{practice_id}/results")
# async def get_practice_results(practice_id: str):
#     try:
#         if practice_id not in practice_sessions:
#             raise HTTPException(status_code=404, detail="Practice session not found")
        
#         practice_session = practice_sessions[practice_id]
#         results = practice_session.get_results()
        
#         return JSONResponse(results)
    
#     except Exception as e:
#         logger.exception("Error getting practice results")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.post("/practice/reset")
# async def reset_practice(request: Request):
#     try:
#         data = await request.json()
#         practice_id = data.get("practice_id")
        
#         if practice_id and practice_id in practice_sessions:
#             del practice_sessions[practice_id]
#             logger.info(f"Reset practice session {practice_id}")
        
#         return JSONResponse({"status": "success"})
    
#     except Exception as e:
#         logger.exception("Error resetting practice")
#         raise HTTPException(status_code=500, detail=str(e))

# # Additional utility endpoints
# @app.get("/health")
# async def health_check():
#     return JSONResponse({
#         "status": "healthy",
#         "timestamp": datetime.now().isoformat(),
#         "active_sessions": len(session_data),
#         "active_practice_sessions": len(practice_sessions)
#     })
    
    
# @app.get("/practice/{practice_id}/results")
# async def get_practice_results(practice_id: str):
#     try:
#         if practice_id not in practice_sessions:
#             raise HTTPException(status_code=404, detail="Practice session not found")
        
#         practice_session = practice_sessions[practice_id]
#         results = practice_session.get_results()
        
#         # Enhanced results with more details
#         enhanced_results = {
#             "score": results["score"],
#             "total": results["total"],
#             "percentage": results["percentage"],
#             "answers": results["answers"],
#             "completion_time": results["completion_time"].isoformat() if results["completion_time"] else None,
#             "duration": results["duration"],
#             "session_info": {
#                 "practice_id": practice_id,
#                 "session_id": practice_session.session_id,
#                 "questions_completed": len(results["answers"]),
#                 "start_time": practice_session.start_time.isoformat()
#             }
#         }
        
#         return JSONResponse(enhanced_results)
    
#     except Exception as e:
#         logger.exception("Error getting practice results")
#         raise HTTPException(status_code=500, detail=str(e))

# @app.get("/session/{session_id}")
# async def get_session_data(session_id: str):
#     try:
#         if session_id not in session_data:
#             raise HTTPException(status_code=404, detail="Session not found")
        
#         data = session_data[session_id].copy()
        
#         # Ensure we have all required fields with defaults
#         result = {
#             "document_content": data.get("document_content", ""),
#             "file_name": data.get("file_name", ""),
#             "word_count": data.get("word_count", 0),
#             "char_count": data.get("char_count", 0),
#             "questions": data.get("questions", []),
#             "evaluation_metrics": data.get("evaluation_metrics", {}),
#             "upload_time": data.get("upload_time").isoformat() if data.get("upload_time") else None,
#             "processing_time": data.get("processing_time").isoformat() if data.get("processing_time") else None,
#             "answers": []  # Default empty answers array
#         }
        
#         # Try to find associated practice session answers
#         for practice_id, practice_session in practice_sessions.items():
#             if practice_session.session_id == session_id and practice_session.answers:
#                 result["answers"] = practice_session.answers
#                 break
        
#         return JSONResponse(result)
    
#     except Exception as e:
#         logger.exception(f"Error getting session data for {session_id}")
#         raise HTTPException(status_code=500, detail=f"Failed to retrieve session data: {str(e)}")

# # Enhanced PracticeSession class with better error handling
# class PracticeSession:
#     def __init__(self, session_id: str, questions: List[Dict]):
#         self.session_id = session_id
#         self.questions = questions
#         self.current_question = 0
#         self.score = 0
#         self.answers = []
#         self.start_time = datetime.now()
#         self.is_completed = False
    
#     def submit_answer(self, selected_option: str) -> Dict:
#         if self.current_question >= len(self.questions):
#             raise ValueError("No more questions available")
        
#         try:
#             current_q = self.questions[self.current_question]
#             correct_answer = current_q.get("correct_answer", "A")
#             is_correct = selected_option == correct_answer
            
#             # Record answer with all necessary information
#             answer_record = {
#                 "question": current_q.get("question", ""),
#                 "selected": selected_option,
#                 "correct": correct_answer,
#                 "is_correct": is_correct,
#                 "difficulty": current_q.get("difficulty", "Unknown"),
#                 "explanation": current_q.get("explanation", ""),
#                 "question_index": self.current_question,
#                 "timestamp": datetime.now().isoformat()
#             }
            
#             if 'research_metrics' in current_q:
#                 answer_record['quality_index'] = current_q['research_metrics'].get('quality_index', 0)
#                 answer_record['complexity'] = current_q['research_metrics'].get('question_complexity', 0)
            
#             self.answers.append(answer_record)
            
#             if is_correct:
#                 self.score += 1
            
#             # Move to next question
#             self.current_question += 1
            
#             # Mark as completed if this was the last question
#             if self.current_question >= len(self.questions):
#                 self.is_completed = True
            
#             return {
#                 "is_correct": is_correct,
#                 "correct_answer": correct_answer,
#                 "explanation": current_q.get("explanation", ""),
#                 "current_question": self.current_question,
#                 "total_questions": len(self.questions),
#                 "score": self.score,
#                 "is_completed": self.is_completed
#             }
            
#         except Exception as e:
#             logger.error(f"Error submitting answer: {e}")
#             raise ValueError(f"Failed to submit answer: {str(e)}")
    
#     def get_results(self) -> Dict:
#         total = len(self.questions)
#         percentage = (self.score / total * 100) if total > 0 else 0
        
#         return {
#             "score": self.score,
#             "total": total,
#             "percentage": percentage,
#             "answers": self.answers,
#             "completion_time": datetime.now() if self.is_completed else None,
#             "duration": (datetime.now() - self.start_time).total_seconds(),
#             "is_completed": self.is_completed,
#             "questions_attempted": len(self.answers)
#         }

# @app.post("/practice/submit")
# async def submit_answer(request: Request):
#     try:
#         data = await request.json()
#         practice_id = data.get("practice_id")
#         selected_option = data.get("selected_option")
        
#         if not practice_id or practice_id not in practice_sessions:
#             raise HTTPException(status_code=400, detail="Invalid practice session")
        
#         practice_session = practice_sessions[practice_id]
        
#         if practice_session.current_question >= len(practice_session.questions):
#             raise HTTPException(status_code=400, detail="Practice session already completed")
        
#         if not selected_option:
#             raise HTTPException(status_code=400, detail="No answer selected")
        
#         # Submit answer and get result
#         result = practice_session.submit_answer(selected_option)
        
#         # Update session_data with the latest answers if needed
#         if practice_session.session_id in session_data:
#             session_data[practice_session.session_id]["practice_answers"] = practice_session.answers
        
#         logger.info(f"Answer submitted for practice {practice_id}: {selected_option} ({'correct' if result['is_correct'] else 'incorrect'})")
        
#         return JSONResponse(result)
    
#     except ValueError as ve:
#         logger.warning(f"Practice submission error: {ve}")
#         raise HTTPException(status_code=400, detail=str(ve))
#     except Exception as e:
#         logger.exception("Error submitting answer")
#         raise HTTPException(status_code=500, detail=f"Failed to submit answer: {str(e)}")

# # Enhanced error handling middleware
# @app.exception_handler(500)
# async def internal_server_error_handler(request: Request, exc: Exception):
#     logger.error(f"Internal server error: {exc}")
#     return JSONResponse(
#         status_code=500,
#         content={
#             "detail": "Internal server error occurred",
#             "error_type": type(exc).__name__,
#             "timestamp": datetime.now().isoformat()
#         }
#     )

# @app.exception_handler(HTTPException)
# async def http_exception_handler(request: Request, exc: HTTPException):
#     logger.warning(f"HTTP exception: {exc.status_code} - {exc.detail}")
#     return JSONResponse(
#         status_code=exc.status_code,
#         content={
#             "detail": exc.detail,
#             "status_code": exc.status_code,
#             "timestamp": datetime.now().isoformat()
#         }
#     )


# @app.post("/feedback")
# async def submit_feedback(request: Request):
#     """Endpoint for collecting user feedback on question quality"""
#     try:
#         data = await request.json()
#         session_id = data.get("session_id")
#         question_id = data.get("question_id")
#         rating = data.get("rating")  # 1-5 scale
#         comments = data.get("comments", "")
        
#         if not all([session_id, question_id, rating]):
#             raise HTTPException(status_code=400, detail="Missing required fields")
        
#         # Store feedback for future model improvement
#         feedback_data = {
#             "session_id": session_id,
#             "question_id": question_id,
#             "rating": rating,
#             "comments": comments,
#             "timestamp": datetime.now().isoformat()
#         }
        
#         # You could save this to a database for model training
#         logger.info(f"Feedback received: {feedback_data}")
        
#         return JSONResponse({"status": "success", "message": "Feedback recorded"})
    
#     except Exception as e:
#         logger.exception("Error submitting feedback")
#         raise HTTPException(status_code=500, detail=str(e))

# # Cleanup task (optional - runs periodically to clean old sessions)
# @app.on_event("startup")
# async def setup_cleanup_task():
#     import asyncio
    
#     async def cleanup_old_sessions():
#         while True:
#             try:
#                 current_time = datetime.now()
#                 # Clean sessions older than 24 hours
#                 old_sessions = []
#                 for sid, data in session_data.items():
#                     if 'upload_time' in data:
#                         age = current_time - data['upload_time']
#                         if age.total_seconds() > 86400:  # 24 hours
#                             old_sessions.append(sid)
                
#                 for sid in old_sessions:
#                     del session_data[sid]
#                     logger.info(f"Cleaned up old session: {sid}")
                
#                 # Clean old practice sessions (older than 2 hours)
#                 old_practice = []
#                 for pid, session in practice_sessions.items():
#                     age = current_time - session.start_time
#                     if age.total_seconds() > 7200:  # 2 hours
#                         old_practice.append(pid)
                
#                 for pid in old_practice:
#                     del practice_sessions[pid]
#                     logger.info(f"Cleaned up old practice session: {pid}")
                
#                 await asyncio.sleep(3600)  # Run every hour
                
#             except Exception as e:
#                 logger.error(f"Error in cleanup task: {e}")
#                 await asyncio.sleep(3600)
    
#     # Start cleanup task in background
#     asyncio.create_task(cleanup_old_sessions())

# # if __name__ == "__main__":
# #     import uvicorn
# #     uvicorn.run(app, host="0.0.0.0", port=8000)
      
      
    
import os
import json
import uuid
from datetime import datetime
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Dict, List, Optional
import logging
from pathlib import Path

# Import your enhanced QA system
from .qa_system import DocumentQASystem

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Generator Soal AI - Edisi Riset",
    description="Analitik Lanjutan untuk Riset Generasi Soal"
)

templates_dir = Path(__file__).resolve().parent / "templates"
BASE_DIR = Path(__file__).resolve().parent.parent  # naik ke project root
static_dir = BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")

templates = Jinja2Templates(directory=str(templates_dir))

# Global variables
qa_system = None
session_data = {}
practice_sessions = {}

class DocumentProcessRequest(BaseModel):
    document_content: str

class PracticeSession:
    def __init__(self, session_id: str, questions: List[Dict]):
        self.session_id = session_id
        self.questions = questions
        self.current_question = 0
        self.score = 0
        self.answers = []
        self.start_time = datetime.now()
    
    def submit_answer(self, selected_option: str) -> Dict:
        if self.current_question >= len(self.questions):
            raise ValueError("Tidak ada soal lagi")
        
        current_q = self.questions[self.current_question]
        correct_answer = current_q["correct_answer"]
        is_correct = selected_option == correct_answer
        
        # Record answer
        answer_record = {
            "question": current_q["question"],
            "selected": selected_option,
            "correct": correct_answer,
            "is_correct": is_correct,
            "difficulty": current_q.get("difficulty", "Tidak Diketahui"),
            "explanation": current_q.get("explanation", "")
        }
        
        if 'research_metrics' in current_q:
            answer_record['quality_index'] = current_q['research_metrics'].get('quality_index', 0)
        
        self.answers.append(answer_record)
        
        if is_correct:
            self.score += 1
        
        # Move to next question
        self.current_question += 1
        
        return {
            "is_correct": is_correct,
            "correct_answer": correct_answer,
            "explanation": current_q.get("explanation", ""),
            "current_question": self.current_question,
            "total_questions": len(self.questions),
            "score": self.score
        }
    
    def get_results(self) -> Dict:
        total = len(self.questions)
        percentage = (self.score / total * 100) if total > 0 else 0
        
        return {
            "score": self.score,
            "total": total,
            "percentage": percentage,
            "answers": self.answers,
            "completion_time": datetime.now(),
            "duration": (datetime.now() - self.start_time).total_seconds()
        }

def serialize_datetime(obj):
    """Fungsi untuk mengkonversi datetime ke string ISO format"""
    if isinstance(obj, datetime):
        return obj.isoformat()
    elif isinstance(obj, dict):
        return {key: serialize_datetime(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [serialize_datetime(item) for item in obj]
    else:
        return obj

@app.on_event("startup")
async def startup_event():
    global qa_system
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        logger.error("Variabel environment GEMINI_API_KEY tidak diatur")
        raise RuntimeError("Variabel environment GEMINI_API_KEY tidak diatur")
    qa_system = DocumentQASystem(gemini_api_key)
    logger.info("Sistem QA Ditingkatkan berhasil diinisialisasi")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        # Check file size (max 10MB)
        file_content = await file.read()
        if len(file_content) > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File terlalu besar! Maksimal 10MB.")
        
        # Extract text from file
        document_content = qa_system.extract_text_from_file(file_content, file.content_type)
        
        # Calculate statistics
        word_count = len(document_content.split())
        char_count = len(document_content)
        
        # Generate a session ID
        session_id = str(uuid.uuid4())
        
        # Store document content in session data
        session_data[session_id] = {
            "document_content": document_content,
            "file_name": file.filename,
            "word_count": word_count,
            "char_count": char_count,
            "upload_time": datetime.now()
        }
        
        return JSONResponse({
            "session_id": session_id,
            "word_count": word_count,
            "char_count": char_count,
            "preview": document_content[:500] + "..." if len(document_content) > 500 else document_content
        })
    
    except Exception as e:
        logger.error(f"Error memproses file: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/process")
async def process_document(request: Request):
    try:
        data = await request.json()
        session_id = data.get("session_id")
        
        if not session_id or session_id not in session_data:
            raise HTTPException(status_code=400, detail="ID sesi tidak valid")
        
        document_content = session_data[session_id]["document_content"]
        
        # Process the document with enhanced system
        result = qa_system.process_document(document_content)
        
        if result.get('error'):
            logger.error(f"Error memproses dokumen: {result['error']}")
            return JSONResponse({
                "status": "error",
                "message": result['error']
            })
        
        # Store questions and metrics in session data
        session_data[session_id]["questions"] = result["questions"]
        session_data[session_id]["evaluation_metrics"] = result["evaluation_metrics"]
        session_data[session_id]["processing_time"] = datetime.now()
        
        # Enhanced response with better metadata
        return JSONResponse({
            "status": "success",
            "questions": result["questions"],
            "evaluation_metrics": result["evaluation_metrics"],
            "metadata": {
                "questions_generated": len(result["questions"]),
                "chunk_count": result["metadata"].get("chunk_count", 0),
                "processing_time": result["metadata"].get("processing_time", "N/A"),
                "average_quality": result["evaluation_metrics"].get("mean_quality_index", 0),
                "system_performance": result["evaluation_metrics"].get("overall_system_performance", 0)
            }
        })
    
    except Exception as e:
        logger.exception("Error dalam process_document")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/session/{session_id}")
async def get_session_data(session_id: str):
    try:
        if session_id not in session_data:
            raise HTTPException(status_code=404, detail="Sesi tidak ditemukan")
        
        data = session_data[session_id].copy()
        
        # Serialize datetime objects
        serialized_data = serialize_datetime(data)
        
        # Ensure we have all required fields with defaults
        result = {
            "document_content": serialized_data.get("document_content", ""),
            "file_name": serialized_data.get("file_name", ""),
            "word_count": serialized_data.get("word_count", 0),
            "char_count": serialized_data.get("char_count", 0),
            "questions": serialized_data.get("questions", []),
            "evaluation_metrics": serialized_data.get("evaluation_metrics", {}),
            "upload_time": serialized_data.get("upload_time"),
            "processing_time": serialized_data.get("processing_time"),
            "answers": []  # Default empty answers array
        }
        
        # Try to find associated practice session answers
        for practice_id, practice_session in practice_sessions.items():
            if practice_session.session_id == session_id and practice_session.answers:
                result["answers"] = practice_session.answers
                break
        
        return JSONResponse(result)
    
    except Exception as e:
        logger.exception(f"Error mendapatkan data sesi untuk {session_id}")
        raise HTTPException(status_code=500, detail=f"Gagal mengambil data sesi: {str(e)}")

@app.post("/export/json")
async def export_json(request: Request):
    try:
        data = await request.json()
        session_id = data.get("session_id")
        
        if not session_id or session_id not in session_data:
            raise HTTPException(status_code=400, detail="ID sesi tidak valid")
        
        questions = session_data[session_id].get("questions", [])
        
        if not questions:
            raise HTTPException(status_code=400, detail="Tidak ada soal untuk diekspor")
        
        # Enhanced JSON export with metadata
        export_data = {
            "metadata": {
                "waktu_ekspor": datetime.now().isoformat(),
                "session_id": session_id,
                "nama_file": session_data[session_id].get("file_name", "tidak_diketahui"),
                "total_soal": len(questions),
                "metrik_evaluasi": session_data[session_id].get("evaluation_metrics", {})
            },
            "questions": questions
        }
        
        # Serialize datetime objects
        export_data = serialize_datetime(export_data)
        json_content = json.dumps(export_data, indent=2, ensure_ascii=False)
        
        return JSONResponse({
            "filename": f"soal_enhanced_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            "content": json_content
        })
    
    except Exception as e:
        logger.exception("Error mengekspor JSON")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/export/csv")
async def export_csv(request: Request):
    try:
        data = await request.json()
        session_id = data.get("session_id")
        
        if not session_id or session_id not in session_data:
            raise HTTPException(status_code=400, detail="ID sesi tidak valid")
        
        questions = session_data[session_id].get("questions", [])
        
        if not questions:
            raise HTTPException(status_code=400, detail="Tidak ada soal untuk diekspor")
        
        # Enhanced CSV export with more research metrics
        csv_lines = [
            "ID_Soal,Soal,Tingkat_Kesulitan,Topik,Level_Kognitif,Kesamaan_Semantik,Kompleksitas_Soal,Koherensi_Jawaban,Cakupan_Konten,Keterbacaan,Indeks_Kualitas,Metode_Generasi"
        ]
        
        for i, q in enumerate(questions):
            question_text = q['question'].replace(',', ';').replace('\n', ' ')[:100]
            rm = q.get('research_metrics', {})
            
            csv_lines.append(
                f"S{i+1},\"{question_text}\",{q.get('difficulty', 'Tidak Diketahui')},"
                f"{q.get('topic', 'Umum')},{q.get('cognitive_level', 'N/A')},"
                f"{rm.get('semantic_similarity', 0):.3f},"
                f"{rm.get('question_complexity', 0):.3f},"
                f"{rm.get('answer_coherence', 0):.3f},"
                f"{rm.get('content_coverage', 0):.3f},"
                f"{rm.get('readability', 0):.3f},"
                f"{rm.get('quality_index', 0):.3f},"
                f"{q.get('generated_method', 'standar')}"
            )
        
        csv_content = "\n".join(csv_lines)
        
        return JSONResponse({
            "filename": f"data_riset_enhanced_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "content": csv_content
        })
    
    except Exception as e:
        logger.exception("Error mengekspor CSV")
        raise HTTPException(status_code=500, detail=str(e))

# Enhanced Practice Mode Endpoints
@app.post("/practice/start")
async def start_practice(request: Request):
    try:
        data = await request.json()
        session_id = data.get("session_id")
        
        if not session_id or session_id not in session_data:
            raise HTTPException(status_code=400, detail="ID sesi tidak valid")
        
        questions = session_data[session_id].get("questions", [])
        
        if not questions:
            raise HTTPException(status_code=400, detail="Tidak ada soal tersedia untuk mode latihan")
        
        # Create new practice session
        practice_id = str(uuid.uuid4())
        practice_session = PracticeSession(session_id, questions)
        practice_sessions[practice_id] = practice_session
        
        logger.info(f"Memulai sesi latihan {practice_id} dengan {len(questions)} soal")
        
        return JSONResponse({
            "practice_id": practice_id,
            "total_questions": len(questions),
            "session_info": {
                "start_time": practice_session.start_time.isoformat(),
                "questions_available": len(questions)
            }
        })
    
    except Exception as e:
        logger.exception("Error memulai mode latihan")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/practice/submit")
async def submit_answer(request: Request):
    try:
        data = await request.json()
        practice_id = data.get("practice_id")
        selected_option = data.get("selected_option")
        
        if not practice_id or practice_id not in practice_sessions:
            raise HTTPException(status_code=400, detail="Sesi latihan tidak valid")
        
        practice_session = practice_sessions[practice_id]
        
        if practice_session.current_question >= len(practice_session.questions):
            raise HTTPException(status_code=400, detail="Sesi latihan sudah selesai")
        
        if not selected_option:
            raise HTTPException(status_code=400, detail="Tidak ada jawaban yang dipilih")
        
        # Submit answer and get result
        result = practice_session.submit_answer(selected_option)
        
        # Update session_data with the latest answers if needed
        if practice_session.session_id in session_data:
            session_data[practice_session.session_id]["practice_answers"] = practice_session.answers
        
        logger.info(f"Jawaban dikirim untuk latihan {practice_id}: {selected_option} ({'benar' if result['is_correct'] else 'salah'})")
        
        return JSONResponse(result)
    
    except ValueError as ve:
        logger.warning(f"Error pengiriman latihan: {ve}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.exception("Error mengirim jawaban")
        raise HTTPException(status_code=500, detail=f"Gagal mengirim jawaban: {str(e)}")

@app.get("/practice/{practice_id}/results")
async def get_practice_results(practice_id: str):
    try:
        if practice_id not in practice_sessions:
            raise HTTPException(status_code=404, detail="Sesi latihan tidak ditemukan")
        
        practice_session = practice_sessions[practice_id]
        results = practice_session.get_results()
        
        # Serialize datetime objects in results
        serialized_results = serialize_datetime(results)
        
        # Enhanced results with more details
        enhanced_results = {
            "score": serialized_results["score"],
            "total": serialized_results["total"],
            "percentage": serialized_results["percentage"],
            "answers": serialized_results["answers"],
            "completion_time": serialized_results.get("completion_time"),
            "duration": serialized_results["duration"],
            "session_info": {
                "practice_id": practice_id,
                "session_id": practice_session.session_id,
                "questions_completed": len(serialized_results["answers"]),
                "start_time": practice_session.start_time.isoformat()
            }
        }
        
        return JSONResponse(enhanced_results)
    
    except Exception as e:
        logger.exception("Error mendapatkan hasil latihan")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/practice/reset")
async def reset_practice(request: Request):
    try:
        data = await request.json()
        practice_id = data.get("practice_id")
        
        if practice_id and practice_id in practice_sessions:
            del practice_sessions[practice_id]
            logger.info(f"Reset sesi latihan {practice_id}")
        
        return JSONResponse({"status": "success"})
    
    except Exception as e:
        logger.exception("Error mereset latihan")
        raise HTTPException(status_code=500, detail=str(e))

# Additional utility endpoints
@app.get("/health")
async def health_check():
    return JSONResponse({
        "status": "sehat",
        "timestamp": datetime.now().isoformat(),
        "active_sessions": len(session_data),
        "active_practice_sessions": len(practice_sessions)
    })

@app.post("/feedback")
async def submit_feedback(request: Request):
    """Endpoint untuk mengumpulkan feedback pengguna tentang kualitas soal"""
    try:
        data = await request.json()
        session_id = data.get("session_id")
        question_id = data.get("question_id")
        rating = data.get("rating")  # skala 1-5
        comments = data.get("comments", "")
        
        if not all([session_id, question_id, rating]):
            raise HTTPException(status_code=400, detail="Field yang diperlukan tidak lengkap")
        
        # Store feedback for future model improvement
        feedback_data = {
            "session_id": session_id,
            "question_id": question_id,
            "rating": rating,
            "comments": comments,
            "timestamp": datetime.now().isoformat()
        }
        
        # You could save this to a database for model training
        logger.info(f"Feedback diterima: {feedback_data}")
        
        return JSONResponse({"status": "success", "message": "Feedback telah dicatat"})
    
    except Exception as e:
        logger.exception("Error mengirim feedback")
        raise HTTPException(status_code=500, detail=str(e))

# Enhanced error handling middleware
@app.exception_handler(500)
async def internal_server_error_handler(request: Request, exc: Exception):
    logger.error(f"Error server internal: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Terjadi error server internal",
            "error_type": type(exc).__name__,
            "timestamp": datetime.now().isoformat()
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.warning(f"HTTP exception: {exc.status_code} - {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "status_code": exc.status_code,
            "timestamp": datetime.now().isoformat()
        }
    )

# Cleanup task (optional - runs periodically to clean old sessions)
@app.on_event("startup")
async def setup_cleanup_task():
    import asyncio
    
    async def cleanup_old_sessions():
        while True:
            try:
                current_time = datetime.now()
                # Clean sessions older than 24 hours
                old_sessions = []
                for sid, data in session_data.items():
                    if 'upload_time' in data:
                        age = current_time - data['upload_time']
                        if age.total_seconds() > 86400:  # 24 hours
                            old_sessions.append(sid)
                
                for sid in old_sessions:
                    del session_data[sid]
                    logger.info(f"Membersihkan sesi lama: {sid}")
                
                # Clean old practice sessions (older than 2 hours)
                old_practice = []
                for pid, session in practice_sessions.items():
                    age = current_time - session.start_time
                    if age.total_seconds() > 7200:  # 2 hours
                        old_practice.append(pid)
                
                for pid in old_practice:
                    del practice_sessions[pid]
                    logger.info(f"Membersihkan sesi latihan lama: {pid}")
                
                await asyncio.sleep(3600)  # Run every hour
                
            except Exception as e:
                logger.error(f"Error dalam tugas cleanup: {e}")
                await asyncio.sleep(3600)
    
    # Start cleanup task in background
    asyncio.create_task(cleanup_old_sessions())