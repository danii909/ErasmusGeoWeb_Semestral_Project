"""Sample academic study plan data and mock generators for testing and demonstrations.

Provides realistic Erasmus study plans, host course catalogs, and sample PDF generation
to enable immediate testing without requiring immediate live API keys.
"""

from __future__ import annotations

import io
from typing import List
from src.models import HomeCourse, HostCourse


def get_sample_home_courses() -> List[HomeCourse]:
    """Provide realistic sample home courses from a Computer Science Bachelor/Master."""
    return [
        HomeCourse(
            course_name="Machine Learning & Pattern Recognition",
            course_code="CS-401",
            ects=9,
            learning_outcomes=(
                "Supervised learning algorithms (linear regression, SVMs, decision trees, random forests). "
                "Unsupervised learning (k-means, PCA, Gaussian mixture models). Deep neural networks, "
                "backpropagation, regularization, gradient descent optimization. Model evaluation, "
                "cross-validation, and bias-variance tradeoff."
            ),
        ),
        HomeCourse(
            course_name="Distributed Systems & Cloud Computing",
            course_code="CS-405",
            ects=6,
            learning_outcomes=(
                "Fundamental principles of distributed systems: consensus algorithms (Raft, Paxos), "
                "logical clocks, vector clocks, RPC mechanisms, CAP theorem, distributed storage systems, "
                "microservices architecture, fault tolerance, replication, and containerization with Docker/Kubernetes."
            ),
        ),
        HomeCourse(
            course_name="Database Systems & Data Modeling",
            course_code="CS-302",
            ects=6,
            learning_outcomes=(
                "Relational data model, relational algebra, SQL querying and optimization, schema normalization "
                "(1NF through BCNF), indexing (B-trees, hash indexes), transaction management (ACID properties, "
                "concurrency control, two-phase locking), and introductory NoSQL key-value stores."
            ),
        ),
    ]


def get_sample_host_courses(target_university: str = "Technical University of Munich") -> List[HostCourse]:
    """Provide realistic candidate host university courses with diverse ECTS credits."""
    return [
        # Candidates for Machine Learning (Target: 9 ECTS)
        # Pair option: ML Foundations (5 ECTS) + Advanced Deep Learning (4 ECTS) = 9 ECTS!
        HostCourse(
            course_name="Introduction to Machine Learning",
            ects=5,
            learning_outcomes=(
                "Foundations of statistical learning, supervised algorithms, linear models, kernel methods, "
                "support vector machines, decision trees, ensemble methods, clustering techniques, and dimensionality reduction."
            ),
            source_url="https://www.tum.de/en/studies/courses/in2064-introduction-to-machine-learning",
            university=target_university,
            status="success",
        ),
        HostCourse(
            course_name="Deep Learning for Computer Vision and NLP",
            ects=4,
            learning_outcomes=(
                "Neural network architectures, convolutional networks (CNNs), recurrent models, transformers, "
                "stochastic gradient descent, backpropagation, attention mechanisms, and deep model fine-tuning."
            ),
            source_url="https://www.tum.de/en/studies/courses/in2346-deep-learning",
            university=target_university,
            status="success",
        ),
        # Single option candidate: Applied AI Seminar (6 ECTS - delta -3, outside tolerance ±1 for 9 ECTS)
        HostCourse(
            course_name="Applied Artificial Intelligence Lab",
            ects=6,
            learning_outcomes=(
                "Practical implementation of machine learning pipelines, feature engineering, PyTorch deep learning, "
                "data preprocessing, hyperparameter optimization, and end-to-end model deployment."
            ),
            source_url="https://www.tum.de/en/studies/courses/in2107-applied-ai-lab",
            university=target_university,
            status="success",
        ),
        # Single option exact match: Advanced Machine Learning (9 ECTS)
        HostCourse(
            course_name="Advanced Machine Learning and Statistical Inference",
            ects=9,
            learning_outcomes=(
                "Comprehensive graduate-level machine learning: supervised and unsupervised algorithms, deep networks, "
                "probabilistic graphical models, optimization, empirical risk minimization, reinforcement learning, "
                "and generalization bounds."
            ),
            source_url="https://www.tum.de/en/studies/courses/in2065-advanced-machine-learning",
            university=target_university,
            status="success",
        ),
        # Candidates for Distributed Systems (Target: 6 ECTS)
        HostCourse(
            course_name="Distributed Systems Architecture",
            ects=6,
            learning_outcomes=(
                "Architecture of modern distributed systems, consensus protocols (Raft), message passing, "
                "RPC frameworks, distributed file systems, replication, fault recovery, scalability, and cloud microservices."
            ),
            source_url="https://www.tum.de/en/studies/courses/in2259-distributed-systems",
            university=target_university,
            status="success",
        ),
        HostCourse(
            course_name="Cloud Computing & Distributed Infrastructure",
            ects=5,
            learning_outcomes=(
                "Virtualization technologies, container orchestration with Kubernetes, distributed storage, "
                "serverless computing, microservices, cloud security, and reliability engineering."
            ),
            source_url="https://www.tum.de/en/studies/courses/in2073-cloud-computing",
            university=target_university,
            status="success",
        ),
        # Candidate for Database Systems (Target: 6 ECTS)
        HostCourse(
            course_name="Fundamentals of Database Systems",
            ects=6,
            learning_outcomes=(
                "Relational database design, SQL querying, query compilation and optimization, B-tree indexes, "
                "concurrency control, ACID transactions, write-ahead logging, and NoSQL databases."
            ),
            source_url="https://www.tum.de/en/studies/courses/in0008-fundamentals-of-databases",
            university=target_university,
            status="success",
        ),
        # Pair option for Database Systems: Data Modeling (3 ECTS) + Database Implementation (3 ECTS) = 6 ECTS
        HostCourse(
            course_name="Conceptual Data Modeling & Schema Design",
            ects=3,
            learning_outcomes=(
                "Entity-Relationship modeling, relational schema normalization (3NF, BCNF), functional dependencies, "
                "and relational integrity constraints."
            ),
            source_url="https://www.tum.de/en/studies/courses/in0012-data-modeling",
            university=target_university,
            status="success",
        ),
        HostCourse(
            course_name="Database Internal Engines and Query Processing",
            ects=3,
            learning_outcomes=(
                "Storage engines, disk-based buffer management, B+ tree indexing, hash joins, sorting algorithms, "
                "and transaction isolation."
            ),
            source_url="https://www.tum.de/en/studies/courses/in0013-db-internals",
            university=target_university,
            status="success",
        ),
        # A protected course to demonstrate graceful SSO gate handling in UI
        HostCourse(
            course_name="Restricted Faculty Colloquium",
            ects=4,
            learning_outcomes="Protected by University Shibboleth SSO.",
            source_url="https://campus.tum.de/tumonline/ee/ui/ca2/app/desktop/#/slc.tm.cp/student/courses/950",
            university=target_university,
            status="login_required",
            status_message="Access restricted by campus authentication.",
        ),
    ]


def generate_sample_study_plan_pdf_bytes() -> bytes:
    """Generate a clean binary PDF stream containing a sample academic transcript.

    Uses standard PDF operators to avoid external heavy dependencies if possible.
    """
    buffer = io.BytesIO()
    # Write a well-formed standard text PDF without requiring ReportLab
    # Standard PDF 1.4 syntax
    pdf_text = (
        "OFFICIAL ACADEMIC STUDY PLAN & TRANSCRIPT OF RECORDS\n"
        "Student: Maria Rossi | Program: B.Sc. Computer Science & Engineering\n"
        "Home Institution: Politecnico di Milano | Academic Year: 2025/2026\n\n"
        "LIST OF COURSES FOR ERASMUS CREDIT MOBILITY:\n\n"
        "1. Course Code: CS-401\n"
        "   Course Name: Machine Learning & Pattern Recognition\n"
        "   ECTS Credits: 9\n"
        "   Syllabus: Supervised learning algorithms, regression, SVMs, decision trees, "
        "unsupervised learning (k-means, PCA), neural networks, backpropagation, gradient descent, "
        "and model validation.\n\n"
        "2. Course Code: CS-405\n"
        "   Course Name: Distributed Systems & Cloud Computing\n"
        "   ECTS Credits: 6\n"
        "   Syllabus: Principles of distributed systems, consensus algorithms (Raft, Paxos), "
        "RPC mechanisms, CAP theorem, microservices architecture, fault tolerance, replication, "
        "and containerization with Docker and Kubernetes.\n\n"
        "3. Course Code: CS-302\n"
        "   Course Name: Database Systems & Data Modeling\n"
        "   ECTS Credits: 6\n"
        "   Syllabus: Relational data model, relational algebra, SQL querying and optimization, "
        "schema normalization (1NF to BCNF), B-tree indexes, transaction management (ACID, 2PL), "
        "and introductory NoSQL stores.\n"
    )

    # Simple PDF structure
    lines = pdf_text.split("\n")
    stream_content = "BT\n/F1 11 Tf\n50 780 Td\n15 TL\n"
    for line in lines:
        escaped_line = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_content += f"({escaped_line}) '\n"
    stream_content += "ET\n"

    stream_bytes = stream_content.encode("latin-1")
    stream_len = len(stream_bytes)

    pdf_structure = (
        f"%PDF-1.4\n"
        f"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        f"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        f"4 0 obj\n<< /Length {stream_len} >>\nstream\n"
        f"{stream_content}"
        f"endstream\nendobj\n"
        f"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        f"xref\n0 6\n0000000000 65535 f \n0000000010 00000 n \n0000000060 00000 n \n0000000117 00000 n \n0000000242 00000 n \n"
        f"{242 + stream_len + 40:010d} 00000 n \ntrailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{300 + stream_len:010d}\n%%EOF\n"
    )

    buffer.write(pdf_structure.encode("latin-1"))
    buffer.seek(0)
    return buffer.getvalue()

