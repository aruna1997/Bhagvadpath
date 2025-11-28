import gradio as gr
from src.search import RAGSearch

# Initialize RAG Search (this will auto-load or build the index)
print("[INFO] Initializing RAG Search system...")
rag_search = RAGSearch()
print("[INFO] RAG Search system ready!")

def search_and_display(query: str, top_k: int):
    """
    Perform RAG search and return both raw results and summary
    """
    if not query.strip():
        return "⚠️ Please enter your query", ""
    
    try:
        # Get raw search results
        results = rag_search.vectorstore.query(query, top_k=top_k)
        
        # Format raw results
        raw_results = "### 📚 Retrieved Documents:\n\n"
        for i, result in enumerate(results, 1):
            metadata = result.get("metadata", {})
            text = metadata.get("text", "No content available")
            distance = result.get("distance", 0)
            raw_results += f"**Result {i}** (Distance: {distance:.4f})\n\n"
            raw_results += f"{text}\n\n"
            raw_results += "---\n\n"
        
        # Get AI summary
        print(f"[DEBUG] Generating summary for query: {query}")
        try:
            summary = rag_search.search_and_summarize(query, top_k=top_k)
            print(f"[DEBUG] Summary generated successfully")
            summary_text = f"### 🤖 AI Summary:\n\n{summary}"
        except Exception as llm_error:
            print(f"[ERROR] LLM Error: {str(llm_error)}")
            import traceback
            traceback.print_exc()
            summary_text = f"### 🤖 AI Summary:\n\n⚠️ Error generating summary: {str(llm_error)}\n\nPlease check your API key and model configuration."
        
        return raw_results, summary_text
    
    except Exception as e:
        print(f"[ERROR] General Error: {str(e)}")
        import traceback
        traceback.print_exc()
        error_msg = f"❌ Error: {str(e)}"
        return error_msg, error_msg

# Create Gradio interface
with gr.Blocks(title="BhagvadGita") as demo:
    gr.Markdown(
        """
        # 🔍 Bhagvad path
        ### Smart Search for Timeless Wisdom
        Ask, search, and understand the Gita instantly.
        """
    )
    
    with gr.Row():
        with gr.Column(scale=4):
            query_input = gr.Textbox(
                label="Search Query",
                placeholder="e.g., What is Bhagvad marg?",
                lines=2
            )
        with gr.Column(scale=1):
            top_k_slider = gr.Slider(
                minimum=1,
                maximum=20,
                value=3,
                step=1,
                label="Number of Results",
                info="How many documents to retrieve"
            )
    
    search_btn = gr.Button("🔍 Search", variant="primary", size="lg")
    
    gr.Markdown("---")
    
    with gr.Row():
        with gr.Column():
            summary_output = gr.Markdown(
                label="AI Summary",
                value="*AI-generated summary will appear here...*"
            )
        
        with gr.Column():
            results_output = gr.Markdown(
                label="Retrieved Documents",
                value="*Retrieved documents will appear here...*"
            )
    
    # Button click handler
    search_btn.click(
        fn=search_and_display,
        inputs=[query_input, top_k_slider],
        outputs=[results_output, summary_output]
    )
    
    # Enter key handler
    query_input.submit(
        fn=search_and_display,
        inputs=[query_input, top_k_slider],
        outputs=[results_output, summary_output]
    )
    
    gr.Markdown(
        """
        ---
        💡 **Tips:**
        - Try asking specific questions about the documents
        - Adjust the number of results to get more or less context
        - Press Enter or click Search to submit your query
        """
    )

if __name__ == "__main__":
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860)
