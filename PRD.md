# Product Requirements Document (PRD) — CDS Q&A Assistant

## 1. Overview
CDS Q&A Assistant is a web-based platform for uploading, analyzing, and querying tabular data (CSV, XLSX, XLS) using natural language. It consists of a React/Next.js frontend and a FastAPI backend, supporting data upload, preview, automated analysis, and Q&A via AI.

---

## 2. Objectives
- Enable users to upload tabular datasets (CSV, XLSX, XLS).
- Provide instant data preview and metadata.
- Allow users to ask questions about their data using natural language.
- Generate automated exploratory data analysis (EDA) reports.
- Support secure, scalable, and user-friendly workflows.

---

## 3. User Roles
- **End User**: Uploads data, previews files, asks questions, and downloads reports.
- **Admin (optional/future)**: Manages files, monitors usage, and configures system settings.

---

## 4. Features & Requirements

### 4.1 File Upload & Management
- Users can upload CSV, XLSX, or XLS files.
- Uploaded files are stored with unique IDs and metadata (filename, size, columns, rows, description, timestamp).
- Users can view a list of uploaded files, preview contents, and delete files.

### 4.2 Data Preview
- Users can preview the first N rows and see column names and row counts for each uploaded file.

### 4.3 Q&A Assistant
- Users select a file and ask questions in natural language.
- The system uses AI (OpenAI API) and custom analysis functions to answer questions about the data.
- Supported queries include summaries, column statistics, data quality, outlier detection, correlations, and more.

### 4.4 Automated EDA
- Users can request a full exploratory data analysis (EDA) report.
- The backend generates and returns structured analysis, including:
  - Dataset overview
  - Data quality checks
  - Value distributions
  - Cardinality analysis
  - Outlier detection
  - Correlation analysis
  - Datetime feature analysis
  - ID/index detection

### 4.5 Report Generation (optional/future)
- Generate and download reports in Markdown or HTML format.

---

## 5. User Stories

### US1: File Upload
- As a user, I want to upload CSV/XLSX/XLS files so I can analyze my data.

### US2: File Preview
- As a user, I want to preview uploaded files to verify their contents before analysis.

### US3: Q&A on Data
- As a user, I want to ask questions about my data and receive instant, AI-powered answers.

### US4: Automated EDA
- As a user, I want to generate a comprehensive EDA report for my dataset.

### US5: File Management
- As a user, I want to view, select, and delete my uploaded files.

---

## 6. Acceptance Criteria

- Users can upload, preview, and delete files via the UI.
- Uploaded files are listed with metadata and preview capability.
- Users can select a file and interact with the Q&A assistant.
- The Q&A assistant provides relevant, accurate answers using both AI and custom analysis.
- EDA reports are generated and accessible for each file.
- All API endpoints return appropriate status codes and error messages.

---

## 7. Technical Stack

- **Frontend**: React, Next.js, Tailwind CSS, React Dropzone
- **Backend**: FastAPI, Pandas, OpenAI API, Pydantic
- **Storage**: Local file system (uploads/ directory)
- **Integration**: RESTful API, CORS enabled for local development

---

## 8. Non-Functional Requirements

- Responsive and accessible UI.
- Secure file handling and error management.
- Scalable backend for handling large files and concurrent users.
- Configurable OpenAI API integration.

---

## 9. Future Enhancements

- User authentication and authorization.
- Cloud storage integration.
- Advanced report customization and export.
- Admin dashboard for monitoring and management.