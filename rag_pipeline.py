import os
import re

KB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base")

class RAGPipeline:
    def __init__(self):
        self.chunks = []
        self.load_documents()

    def load_documents(self):
        """Loads and chunks all markdown files from the knowledge base directory."""
        if not os.path.exists(KB_DIR):
            print(f"[RAG] Warning: Knowledge base directory {KB_DIR} does not exist.")
            return

        for filename in os.listdir(KB_DIR):
            if filename.endswith(".md"):
                filepath = os.path.join(KB_DIR, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()

                # Chunk by markdown headers (H2 and H3)
                # Split content based on headers, keeping the headers
                sections = re.split(r'(?=\n##+ )', content)
                
                doc_title = ""
                # Try to extract the main title
                title_match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
                if title_match:
                    doc_title = title_match.group(1).strip()

                for sec in sections:
                    sec_clean = sec.strip()
                    if not sec_clean:
                        continue
                    
                    # If this is the intro block before any H2 header, group it under the main title
                    self.chunks.append({
                        "source_file": filename,
                        "document_title": doc_title,
                        "content": sec_clean
                    })
        
        print(f"[RAG] Loaded {len(self.chunks)} chunks from knowledge base.")

    def get_target_file(self, department: str) -> str:
        """Helper to map a department to the primary knowledge source file."""
        dep_lower = department.lower() if department else ""
        if "sales" in dep_lower:
            return "pricing_guide.md"
        elif "tech" in dep_lower:
            return "technical_manual.md"
        elif "bill" in dep_lower:
            return "company_policy.md"
        elif "acc" in dep_lower:
            return "faq_document.md"
        return ""

    def retrieve(self, query: str, department: str = None, top_k: int = 1) -> str:
        """
        Retrieves the most relevant chunk(s) from the documents based on query token overlap.
        If a department is specified, it prioritizes search inside that department's primary document.
        """
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        
        scored_chunks = []
        target_file = self.get_target_file(department) if department else None

        for chunk in self.chunks:
            # Filter by department's primary file if specified
            if target_file and chunk["source_file"] != target_file:
                # Give a penalty or skip if it's not the correct department file
                # If target file is set, we only search in that file for accuracy
                continue

            chunk_words = re.findall(r'\b\w+\b', chunk["content"].lower())
            # Calculate simple word overlap score (intersection / union)
            overlap = len(query_words.intersection(chunk_words))
            
            # Simple TF-like weighting: score is based on number of query word matches
            score = 0
            for word in query_words:
                score += chunk_words.count(word)
            
            # Normalize by query length to get a relative match ratio
            if len(query_words) > 0:
                score = score / len(query_words)

            scored_chunks.append((score, chunk))

        # Sort by score descending
        scored_chunks.sort(key=lambda x: x[0], reverse=True)

        # Retrieve top_k results
        results = [chunk for score, chunk in scored_chunks if score > 0]
        
        # If no positive matches in the filtered file, search globally across all files
        if not results and target_file:
            global_scored = []
            for chunk in self.chunks:
                chunk_words = re.findall(r'\b\w+\b', chunk["content"].lower())
                score = sum(chunk_words.count(word) for word in query_words)
                if len(query_words) > 0:
                    score = score / len(query_words)
                global_scored.append((score, chunk))
            global_scored.sort(key=lambda x: x[0], reverse=True)
            results = [chunk for score, chunk in global_scored if score > 0]

        if not results:
            # Fallback if no matching keywords found
            return "No relevant company documents found in the database."

        retrieved_texts = []
        for chunk in results[:top_k]:
            retrieved_texts.append(
                f"Source: {chunk['document_title']} ({chunk['source_file']})\n---\n{chunk['content']}\n"
            )

        return "\n\n".join(retrieved_texts)

if __name__ == "__main__":
    pipeline = RAGPipeline()
    print("\n--- Testing Pricing Guide Query ---")
    print(pipeline.retrieve("pricing plans", "Sales"))
    print("\n--- Testing App Crash Query ---")
    print(pipeline.retrieve("application crashes whenever I upload a file", "Technical Support"))
