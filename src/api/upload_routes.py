import os
import shutil
import uuid
from pathlib import Path
from typing import List
from fastapi import APIRouter, UploadFile, File, HTTPException, Form, Body
from fastapi.responses import JSONResponse
import pandas as pd
from pydantic import BaseModel
import numpy as np
import os
import shutil
import uuid
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from openai import OpenAI
from core.primary_analysis import (
    get_dataset_overview, check_data_quality, analyze_value_distributions,
    check_cardinality, detect_outliers, analyze_correlations,
    check_datetime_features, detect_ids_and_indexes, infer_target_column,
    generate_column_recommendations
)

load_dotenv()

router = APIRouter()

# Create uploads directory if it doesn't exist
UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)

class UploadResponse(BaseModel):
    success: bool
    message: str
    file_id: str
    filename: str
    file_path: str
    file_size: int
    columns: List[str]
    rows: int

class QARequest(BaseModel):
    question: str

class QAResponse(BaseModel):
    answer: str

@router.post("/upload", response_model=UploadResponse)
async def upload_file(
    file: UploadFile = File(...),
    description: str = Form(None)
):
    """
    Upload a CSV or XLSX file for analysis.
    
    Args:
        file: The file to upload (CSV or XLSX format)
        description: Optional description of the file
    
    Returns:
        UploadResponse with file details and metadata
    """
    
    # Validate file type
    allowed_extensions = {'.csv', '.xlsx', '.xls'}
    file_extension = Path(file.filename).suffix.lower()
    
    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"File type not supported. Allowed types: {', '.join(allowed_extensions)}"
        )
    
    # Generate unique file ID
    file_id = str(uuid.uuid4())
    safe_filename = f"{file_id}_{file.filename}"
    file_path = UPLOADS_DIR / safe_filename
    
    try:
        # Save the uploaded file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Read the file to get metadata
        if file_extension == '.csv':
            df = pd.read_csv(file_path)
        else:  # xlsx or xls
            df = pd.read_excel(file_path)
        
        # Get file size
        file_size = os.path.getsize(file_path)
        
        # Get column names and row count
        columns = df.columns.tolist()
        rows = len(df)
        
        # Store metadata in a JSON file for future reference
        metadata = {
            "file_id": file_id,
            "original_filename": file.filename,
            "stored_filename": safe_filename,
            "file_path": str(file_path),
            "file_size": file_size,
            "columns": columns,
            "rows": rows,
            "description": description,
            "upload_timestamp": pd.Timestamp.now().isoformat()
        }
        
        metadata_path = UPLOADS_DIR / f"{file_id}_metadata.json"
        pd.DataFrame([metadata]).to_json(metadata_path, orient='records', indent=2)
        
        return UploadResponse(
            success=True,
            message="File uploaded successfully",
            file_id=file_id,
            filename=file.filename,
            file_path=str(file_path),
            file_size=file_size,
            columns=columns,
            rows=rows
        )
        
    except Exception as e:
        # Clean up file if there was an error
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@router.get("/files")
async def list_uploaded_files():
    """
    List all uploaded files with their metadata.
    """
    files = []
    
    for metadata_file in UPLOADS_DIR.glob("*_metadata.json"):
        try:
            df = pd.read_json(metadata_file, orient='records')
            if not df.empty:
                metadata = df.iloc[0].to_dict()
                files.append(metadata)
        except Exception as e:
            continue
    
    return {"files": files}

@router.get("/files/{file_id}")
async def get_file_info(file_id: str):
    """
    Get information about a specific uploaded file.
    """
    metadata_path = UPLOADS_DIR / f"{file_id}_metadata.json"
    
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    try:
        df = pd.read_json(metadata_path, orient='records')
        if df.empty:
            raise HTTPException(status_code=404, detail="File metadata not found")
        
        metadata = df.iloc[0].to_dict()
        return metadata
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading file metadata: {str(e)}")

@router.delete("/files/{file_id}")
async def delete_file(file_id: str):
    """
    Delete an uploaded file and its metadata.
    """
    metadata_path = UPLOADS_DIR / f"{file_id}_metadata.json"
    
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    try:
        # Read metadata to get file path
        df = pd.read_json(metadata_path, orient='records')
        if df.empty:
            raise HTTPException(status_code=404, detail="File metadata not found")
        
        metadata = df.iloc[0].to_dict()
        file_path = Path(metadata.get('file_path', ''))
        
        # Delete the actual file
        if file_path.exists():
            file_path.unlink()
        
        # Delete metadata file
        metadata_path.unlink()
        
        return {"success": True, "message": "File deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting file: {str(e)}")

@router.get("/files/{file_id}/preview")
async def preview_file(file_id: str, rows: int = None):
    """
    Get a preview of the uploaded file data.
    """
    metadata_path = UPLOADS_DIR / f"{file_id}_metadata.json"
    
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    try:
        df = pd.read_json(metadata_path, orient='records')
        if df.empty:
            raise HTTPException(status_code=404, detail="File metadata not found")
        
        metadata = df.iloc[0].to_dict()
        file_path = Path(metadata.get('file_path', ''))
        
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found on disk")
        
        # Read the file
        file_extension = Path(metadata.get('original_filename', '')).suffix.lower()
        
        if file_extension == '.csv':
            df_data = pd.read_csv(file_path) if rows is None else pd.read_csv(file_path, nrows=rows)
        else:
            df_data = pd.read_excel(file_path) if rows is None else pd.read_excel(file_path, nrows=rows)

        
        df_data = df_data.replace({np.nan: None, np.inf: None, -np.inf: None})

        return {
            "preview": df_data.to_dict(orient='records'),
            "total_rows": metadata.get('rows', 0),
            "columns": metadata.get('columns', [])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading file preview: {str(e)}") 

@router.post("/files/{file_id}/qa", response_model=QAResponse)
async def file_qa(file_id: str, req: QARequest):
    """
    Answer a question about the selected file using specific analysis functions or OpenAI.
    """
    metadata_path = UPLOADS_DIR / f"{file_id}_metadata.json"
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    try:
        df = pd.read_json(metadata_path, orient='records')
        if df.empty:
            raise HTTPException(status_code=404, detail="File metadata not found")
        metadata = df.iloc[0].to_dict()
        file_path = Path(metadata.get('file_path', ''))
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found on disk")
        file_extension = Path(metadata.get('original_filename', '')).suffix.lower()
        if file_extension == '.csv':
            data_df = pd.read_csv(file_path)
        else:
            data_df = pd.read_excel(file_path)
        
        question = req.question.strip().lower()
        
        # Handle specific analysis questions using core functions
        if question == "show me a summary":
            result = get_dataset_overview(data_df)
            
            # Send raw results to OpenAI for narrative
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                client = OpenAI(api_key=api_key)
                prompt = f"""You are a data analyst. Given this dataset overview, provide a friendly, narrative summary:

Raw Data: {result}

Please provide a narrative response that:
1. Explains the dataset size and structure in simple terms
2. Gives context about the dataset size for analysis
3. Keep it concise but informative

Provide the response in plain text format (no markdown)."""
                
                resp = client.chat.completions.create(
                    model=os.getenv("MODEL", "gpt-4o"),
                    messages=[
                        {"role": "system", "content": "You are a helpful data analyst who explains technical concepts in simple terms. Provide responses in plain text without markdown formatting."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                )
                answer = resp.choices[0].message.content.strip()
            else:
                answer = f"OpenAI API key not set. Raw data: {result}"
            
        elif question == "check data quality":
            result = check_data_quality(data_df)
            
            # Send raw results to OpenAI for narrative
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                client = OpenAI(api_key=api_key)
                prompt = f"""You are a data quality analyst. Given this data quality analysis, provide a narrative assessment:

Raw Data Quality Results: {result}

Please provide a narrative response in concise and friendly language.

Provide the response in plain text format (no markdown)."""
                
                resp = client.chat.completions.create(
                    model=os.getenv("MODEL", "gpt-4o"),
                    messages=[
                        {"role": "system", "content": "You are a helpful data quality analyst who explains technical concepts in simple terms. Provide responses in plain text without markdown formatting."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                )
                answer = resp.choices[0].message.content.strip()
            else:
                answer = f"OpenAI API key not set. Raw data: {result}"
            
        elif question == "check cardinality":
            result = check_cardinality(data_df)
            
            # Send raw results to OpenAI for narrative
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                client = OpenAI(api_key=api_key)
                prompt = f"""You are a data analyst. Given this cardinality analysis, provide a narrative explanation:

Raw Cardinality Results: {result}

Please provide a narrative response in concise and friendly language that:
1. Explains the overall cardinality profile
2. Categorizes columns by cardinality levels (low/medium/high)
3. Identifies which columns are likely categorical vs continuous

Provide the response in plain text format (no markdown)."""
                
                resp = client.chat.completions.create(
                    model=os.getenv("MODEL", "gpt-4o"),
                    messages=[
                        {"role": "system", "content": "You are a helpful data analyst who explains technical concepts in simple terms. Provide responses in plain text without markdown formatting."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                )
                answer = resp.choices[0].message.content.strip()
            else:
                answer = f"OpenAI API key not set. Raw data: {result}"
            
        elif question == "perform eda":
            # Run all core analysis steps
            analysis_results = {}
            
            try:
                analysis_results["dataset_overview"] = get_dataset_overview(data_df)
            except Exception as e:
                analysis_results["dataset_overview"] = {"error": str(e)}
            
            try:
                analysis_results["data_quality"] = check_data_quality(data_df)
            except Exception as e:
                analysis_results["data_quality"] = {"error": str(e)}
            
            try:
                analysis_results["value_distributions"] = analyze_value_distributions(data_df)
            except Exception as e:
                analysis_results["value_distributions"] = {"error": str(e)}
            
            try:
                analysis_results["cardinality"] = check_cardinality(data_df)
            except Exception as e:
                analysis_results["cardinality"] = {"error": str(e)}
            
            try:
                analysis_results["outliers"] = detect_outliers(data_df)
            except Exception as e:
                analysis_results["outliers"] = {"error": str(e)}
            
            try:
                analysis_results["correlations"] = analyze_correlations(data_df)
            except Exception as e:
                analysis_results["correlations"] = {"error": str(e)}
            
            try:
                analysis_results["datetime_analysis"] = check_datetime_features(data_df)
            except Exception as e:
                analysis_results["datetime_analysis"] = {"error": str(e)}
            
            try:
                analysis_results["id_detection"] = detect_ids_and_indexes(data_df)
            except Exception as e:
                analysis_results["id_detection"] = {"error": str(e)}
            
            try:
                analysis_results["target_inference"] = infer_target_column(data_df)
            except Exception as e:
                analysis_results["target_inference"] = {"error": str(e)}
            
            try:
                analysis_results["column_recommendations"] = generate_column_recommendations(data_df)
            except Exception as e:
                analysis_results["column_recommendations"] = {"error": str(e)}
            
            # Send all results to OpenAI for narrative
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                client = OpenAI(api_key=api_key)
                prompt = f"""You are a data analyst. Given this comprehensive EDA analysis with all core analysis steps, provide a narrative summary:

Raw EDA Results (All Core Analysis Steps): {analysis_results}

This analysis includes results from all core functions:
- Dataset Overview: Basic dataset information (rows, columns, memory, data types)
- Data Quality: Missing values, duplicates, constant columns, mixed types
- Value Distributions: Statistical analysis (mean, median, std, skew, kurtosis) for all columns
- Cardinality: Unique value counts and categorization for each column
- Outliers: Z-score based outlier detection for numeric columns
- Correlations: Correlation matrix and relationship analysis between numeric variables
- Datetime Analysis: Date/time column detection and analysis
- ID Detection: Identification of unique identifier columns
- Target Inference: Detection of potential target variables for ML
- Column Recommendations: Data quality recommendations for each column

Please provide a narrative response in a concise and friendly language that:
1. Summarizes the dataset overview (size, quality, column types)
2. Explains key findings from distribution analysis (value distributions)
3. Assesses outlier impact and recommendations (outliers)
4. Analyzes correlation patterns and multicollinearity risk (correlations)
5. Evaluates data quality issues and recommendations (data quality)
6. Identifies potential target variables (target inference)
7. Provides insights from cardinality analysis (cardinality)
8. Mentions any datetime features found (datetime analysis)
9. Notes any ID columns detected (id detection)
10. Includes column-specific recommendations (column recommendations)
11. Keep it comprehensive but well-structured

Provide the response in plain text format (no markdown)."""
                
                resp = client.chat.completions.create(
                    model=os.getenv("MODEL", "gpt-4o"),
                    messages=[
                        {"role": "system", "content": "You are a helpful data analyst who explains technical concepts in simple terms. Provide responses in plain text without markdown formatting."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                )
                answer = resp.choices[0].message.content.strip()
            else:
                answer = f"OpenAI API key not set. Raw data: {analysis_results}"
        
        else:
            # Fallback to OpenAI for other questions
            # Replace NaN/Inf for safety
            data_df = data_df.replace({np.nan: None, np.inf: None, -np.inf: None})
            # Prepare context for LLM
            context = (data_df.sample(n=100, random_state=42).to_dict(orient='records')
                        if len(data_df) > 500
                        else data_df.to_dict(orient='records'))
            
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key:
                client = OpenAI(api_key=api_key)
                prompt = (
                    f"You are a Data Science expert. Here is a sample of the data as JSON:\n{context}\n"
                    f"Question: {req.question}\nAnswer in a concise, user-friendly way in plain text format (no markdown)."
                )
                resp = client.chat.completions.create(
                    model=os.getenv("MODEL", "gpt-4o"),
                    messages=[
                        {"role": "system", "content": "You are a helpful data assistant. Provide responses in plain text without markdown formatting."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.3,
                )
                answer = resp.choices[0].message.content.strip()
            else:
                answer = "OpenAI API key not set. Cannot answer question. Here is a sample of the data: " + str(context)
        
        return QAResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error answering question: {str(e)}") 