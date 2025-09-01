import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Optional
import os

# Import our modular components
from .core.config import (
    LLM_PROVIDERS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_RETRIEVAL_K,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    GROQ_API_KEY,
    GROQ_MODELS,
    EMBEDDING_MODEL_INFO,
)
from .core.llm_providers import get_llm_provider
from embedding_manager_simple import SimpleEmbeddingManager
from .core.document_processor import DocumentProcessor
from .core.vector_store import VectorStore
from sample_documents import SAMPLE_DOCUMENTS, get_all_topics

# Try to import UMAP, make it optional
try:
    import umap

    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False

# Page config
st.set_page_config(
    page_title="RAG Learning Playground",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize session state
if "embedding_manager" not in st.session_state:
    st.session_state.embedding_manager = SimpleEmbeddingManager()
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
if "document_processor" not in st.session_state:
    st.session_state.document_processor = DocumentProcessor()
if "documents" not in st.session_state:
    st.session_state.documents = []
if "embeddings" not in st.session_state:
    st.session_state.embeddings = []


def main():
    st.title("RAG Learning Playground")
    st.markdown("Learn how Retrieval-Augmented Generation works interactively")

    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")

        # Embedding model selection
        st.subheader("Embedding Model")

        available_embedding_models = (
            st.session_state.embedding_manager.get_available_models()
        )

        # Find default index
        default_embedding_index = 0
        if DEFAULT_EMBEDDING_MODEL in available_embedding_models:
            default_embedding_index = available_embedding_models.index(
                DEFAULT_EMBEDDING_MODEL
            )

        selected_embedding_model = st.selectbox(
            "Select Embedding Model",
            available_embedding_models,
            index=default_embedding_index,
            help="Models are downloaded automatically when first used",
        )

        # Show model info
        if selected_embedding_model in EMBEDDING_MODEL_INFO:
            info = EMBEDDING_MODEL_INFO[selected_embedding_model]
            st.caption(f"{info['description']} • {info['size']}")

        # LLM Configuration
        st.subheader("Language Model")

        # LLM Provider selection
        provider_options = list(LLM_PROVIDERS.keys())
        default_provider_index = 0
        if DEFAULT_LLM_PROVIDER in provider_options:
            default_provider_index = provider_options.index(DEFAULT_LLM_PROVIDER)

        llm_provider_type = st.selectbox(
            "Select LLM Provider",
            provider_options,
            index=default_provider_index,
            format_func=lambda x: LLM_PROVIDERS[x],
        )

        # Initialize provider and model selection
        llm_provider = None
        selected_llm_model = None

        if llm_provider_type == "groq":
            if GROQ_API_KEY:
                llm_provider = get_llm_provider("groq", api_key=GROQ_API_KEY)
                available_llm_models = GROQ_MODELS

                # Find default model index
                default_model_index = 0
                if DEFAULT_LLM_MODEL in available_llm_models:
                    default_model_index = available_llm_models.index(DEFAULT_LLM_MODEL)

                selected_llm_model = st.selectbox(
                    "Select Model",
                    available_llm_models,
                    index=default_model_index,
                )
                st.success("Groq Cloud connected")
            else:
                st.error(
                    "Groq API key not found. Please add GROQ_API_KEY to your .env file"
                )

        elif llm_provider_type == "ollama":
            llm_provider = get_llm_provider("ollama")
            available_llm_models = llm_provider.get_available_models()
            if available_llm_models:
                selected_llm_model = st.selectbox(
                    "Select Model",
                    available_llm_models,
                )
                st.success("Ollama connected")
            else:
                st.error(
                    "No Ollama models found. Make sure Ollama is running and models are installed"
                )

    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Document Processing",
            "Vector Database",
            "Retrieval Testing",
            "RAG Pipeline",
        ]
    )

    with tab1:
        document_processing_tab(selected_embedding_model)

    with tab2:
        vector_explorer_tab()

    with tab3:
        retrieval_testing_tab()

    with tab4:
        rag_pipeline_tab(llm_provider, selected_llm_model)


def document_processing_tab(embedding_model_name: str):
    st.header("Document Processing & Embedding")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input Documents")

        # Sample documents
        st.write("**Quick Start - Sample Documents**")
        sample_topics = get_all_topics()
        selected_topic = st.selectbox(
            "Choose a sample document",
            [""] + [topic.replace("_", " ").title() for topic in sample_topics],
        )

        if selected_topic:
            topic_key = selected_topic.lower().replace(" ", "_")
            if st.button("Load Sample Document"):
                st.session_state.sample_text = SAMPLE_DOCUMENTS[topic_key]

        # Text input
        default_text = st.session_state.get("sample_text", "")
        text_input = st.text_area(
            "Paste your text here",
            value=default_text,
            height=200,
            placeholder="Enter text to process and embed...",
        )

        # File upload
        uploaded_file = st.file_uploader("Upload a document", type=["txt", "md", "pdf"])
        st.caption("Supported formats: Text (.txt), Markdown (.md), PDF (.pdf)")

        # Chunking settings
        with st.expander("Advanced Settings"):
            chunk_size = st.slider("Chunk Size", 100, 1000, DEFAULT_CHUNK_SIZE)
            chunk_overlap = st.slider("Chunk Overlap", 0, 200, DEFAULT_CHUNK_OVERLAP)

        # Show processing estimate
        if text_input or uploaded_file:
            estimated_chunks = len(text_input or "") // chunk_size + 1
            if estimated_chunks > 50:
                st.warning(
                    f"Large dataset detected (~{estimated_chunks} chunks). Processing may take several minutes."
                )
            elif estimated_chunks > 20:
                st.info(
                    f"Medium dataset (~{estimated_chunks} chunks). Processing may take 1-2 minutes."
                )

        if st.button("Process Documents", type="primary"):
            process_documents(
                text_input,
                uploaded_file,
                embedding_model_name,
                chunk_size,
                chunk_overlap,
            )

    with col2:
        st.subheader("Processing Results")

        if (
            hasattr(st.session_state, "documents")
            and st.session_state.documents is not None
            and len(st.session_state.documents) > 0
        ):
            st.success(
                f"{len(st.session_state.documents)} chunks processed successfully"
            )

            # Show sample chunks
            st.write("**Sample Chunks**")
            for i, doc in enumerate(st.session_state.documents[:3]):
                with st.expander(f"Chunk {i + 1}"):
                    st.write(doc[:200] + "..." if len(doc) > 200 else doc)

            # Embedding info
            model_info = st.session_state.embedding_manager.get_model_info()
            if model_info["dimensions"]:
                st.metric("Embedding Dimensions", model_info["dimensions"])
                st.caption(f"Model: {model_info['name']}")

            # Collection info
            collection_info = st.session_state.vector_store.get_collection_info()
            if collection_info["exists"]:
                st.metric("Documents in Vector Store", collection_info["count"])


def process_documents(
    text_input: str,
    uploaded_file,
    embedding_model_name: str,
    chunk_size: int,
    chunk_overlap: int,
):
    """Process and embed documents using modular components"""

    # Get text content
    content = ""
    if text_input:
        content = text_input
    elif uploaded_file:
        content = st.session_state.document_processor.process_uploaded_file(
            uploaded_file
        )

    if not content:
        st.error("Please provide text input or upload a file")
        return

    # Process text into chunks
    try:
        chunks = st.session_state.document_processor.chunk_text(
            content, chunk_size, chunk_overlap
        )
        if not chunks:
            st.error(
                "No valid chunks created. Please check your text and chunking settings."
            )
            return
    except Exception as e:
        st.error(f"Error processing document: {e}")
        return

    # Load embedding model
    try:
        # Check if model is already loaded
        if (
            hasattr(st.session_state.embedding_manager, "current_model_name")
            and st.session_state.embedding_manager.current_model_name
            == embedding_model_name
        ):
            st.info(f"Using loaded model: {embedding_model_name}")
        else:
            with st.spinner(f"Loading {embedding_model_name}..."):
                st.session_state.embedding_manager.set_model(embedding_model_name)
    except Exception as e:
        st.error(f"Error loading embedding model: {e}")
        return

    # Generate embeddings
    try:
        with st.spinner("Generating embeddings..."):
            embeddings = st.session_state.embedding_manager.encode_documents(chunks)
    except Exception as e:
        st.error(f"Error generating embeddings: {e}")
        return

    # Store in vector database
    try:
        with st.spinner("Storing in vector database..."):
            collection_name = st.session_state.vector_store.create_collection(
                metadata={"embedding_model": embedding_model_name}
            )
            st.session_state.vector_store.add_documents(chunks, embeddings)
    except Exception as e:
        st.error(f"Error storing in vector database: {e}")
        return

    # Update session state
    st.session_state.documents = chunks
    st.session_state.embeddings = embeddings

    st.success("Documents processed and stored successfully!")


def vector_explorer_tab():
    st.header("Vector Database Explorer")

    collection_info = st.session_state.vector_store.get_collection_info()
    if not collection_info["exists"]:
        st.info("Process documents first to explore the vector database.")
        return

    if (
        hasattr(st.session_state, "embeddings")
        and st.session_state.embeddings is not None
        and len(st.session_state.embeddings) > 0
    ):
        # Show visualization directly with default settings
        try:
            # Use default settings for clean display
            create_2d_visualization("PCA", "Viridis", False, False)
        except Exception as e:
            st.error(f"Visualization error: {e}")
            st.info(
                "Try processing more documents or ensure embeddings are generated properly."
            )

        st.divider()

        # Document browser below the visualization
        display_collection_info_bottom(collection_info)


@st.cache_data
def reduce_dimensions(embeddings, method="PCA", n_components=2):
    """Reduce embedding dimensions for visualization"""

    # Convert to numpy array if needed
    if not isinstance(embeddings, np.ndarray):
        embeddings = np.array(embeddings)

    # Check if we have enough samples
    if len(embeddings) < 2:
        raise ValueError("Need at least 2 samples for dimensionality reduction")

    if method == "PCA":
        reducer = PCA(n_components=min(n_components, embeddings.shape[1]))
    elif method == "t-SNE":
        # t-SNE needs at least 4 samples for perplexity=30 (default)
        perplexity = min(30, max(1, len(embeddings) - 1))
        reducer = TSNE(
            n_components=n_components, random_state=42, perplexity=perplexity
        )
    elif method == "UMAP" and UMAP_AVAILABLE:
        n_neighbors = min(15, len(embeddings) - 1)  # UMAP default is 15
        reducer = umap.UMAP(
            n_components=n_components, random_state=42, n_neighbors=max(2, n_neighbors)
        )
    else:
        raise ValueError(f"Unsupported dimensionality reduction method: {method}")

    return reducer.fit_transform(embeddings)


def create_2d_visualization(
    reduction_method, color_scheme, show_clusters=False, show_connections=False
):
    """Create enhanced 2D visualization of embeddings"""
    embeddings_2d = reduce_dimensions(st.session_state.embeddings, reduction_method, 2)

    # Create document previews for hover
    doc_previews = [
        doc[:100] + "..." if len(doc) > 100 else doc
        for doc in st.session_state.documents
    ]

    # Determine colors based on clustering or sequential
    if show_clusters and len(st.session_state.embeddings) >= 3:
        # Perform clustering
        n_clusters = min(5, len(st.session_state.embeddings) // 2)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(st.session_state.embeddings)
        colors = cluster_labels
        color_title = "Cluster"
    else:
        colors = list(range(len(st.session_state.documents)))
        color_title = "Document Index"

    # Create the main figure
    fig = go.Figure()

    # Add similarity connections if requested
    if show_connections and len(st.session_state.embeddings) > 1:
        similarity_matrix = cosine_similarity(st.session_state.embeddings)
        threshold = np.percentile(similarity_matrix, 85)  # Top 15% similarities

        for i in range(len(embeddings_2d)):
            for j in range(i + 1, len(embeddings_2d)):
                if similarity_matrix[i][j] > threshold:
                    fig.add_trace(
                        go.Scatter(
                            x=[embeddings_2d[i, 0], embeddings_2d[j, 0]],
                            y=[embeddings_2d[i, 1], embeddings_2d[j, 1]],
                            mode="lines",
                            line=dict(color="rgba(150,150,150,0.4)", width=1),
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )

    # Add the main scatter plot
    fig.add_trace(
        go.Scatter(
            x=embeddings_2d[:, 0],
            y=embeddings_2d[:, 1],
            mode="markers",
            marker=dict(
                size=12,
                color=colors,
                colorscale=color_scheme.lower(),
                opacity=0.8,
                line=dict(width=1, color="rgba(255,255,255,0.6)"),
                colorbar=dict(title=color_title),
            ),
            text=doc_previews,
            hovertemplate="<b>%{text}</b><br>"
            + f"{reduction_method} 1: %{{x:.3f}}<br>"
            + f"{reduction_method} 2: %{{y:.3f}}<extra></extra>",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Document Embeddings - {reduction_method} (2D)",
            x=0.5,
            font=dict(size=18),
        ),
        xaxis=dict(title=f"{reduction_method} Component 1"),
        yaxis=dict(title=f"{reduction_method} Component 2"),
        showlegend=False,
        height=600,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    st.plotly_chart(fig, use_container_width=True)

    # Show clustering info if enabled
    if show_clusters and len(st.session_state.embeddings) >= 3:
        st.markdown("### Cluster Analysis")
        cluster_info = {}
        for i, label in enumerate(cluster_labels):
            if label not in cluster_info:
                cluster_info[label] = []
            cluster_info[label].append(i)

        cols = st.columns(min(len(cluster_info), 3))
        for i, (cluster_id, doc_indices) in enumerate(cluster_info.items()):
            with cols[i % len(cols)]:
                st.metric(f"Cluster {cluster_id}", len(doc_indices))
                with st.expander(f"View Cluster {cluster_id}"):
                    for idx in doc_indices:
                        st.caption(
                            f"Doc {idx + 1}: {st.session_state.documents[idx][:80]}..."
                        )


def create_3d_visualization(
    reduction_method, color_scheme, show_clusters=False, show_connections=False
):
    """Create stunning 3D visualization of embeddings with advanced features"""
    embeddings_3d = reduce_dimensions(st.session_state.embeddings, reduction_method, 3)

    # Create document previews for hover
    doc_previews = [
        doc[:100] + "..." if len(doc) > 100 else doc
        for doc in st.session_state.documents
    ]

    # Determine colors based on clustering or sequential
    if show_clusters and len(st.session_state.embeddings) >= 3:
        # Perform clustering
        n_clusters = min(5, len(st.session_state.embeddings) // 2)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(st.session_state.embeddings)
        colors = cluster_labels
        color_title = "Cluster"
    else:
        colors = list(range(len(st.session_state.documents)))
        color_title = "Document Index"

    # Create the main figure
    fig = go.Figure()

    # Add similarity connections if requested
    if show_connections and len(st.session_state.embeddings) > 1:
        similarity_matrix = cosine_similarity(st.session_state.embeddings)
        threshold = np.percentile(similarity_matrix, 85)  # Top 15% similarities

        for i in range(len(embeddings_3d)):
            for j in range(i + 1, len(embeddings_3d)):
                if similarity_matrix[i][j] > threshold:
                    fig.add_trace(
                        go.Scatter3d(
                            x=[embeddings_3d[i, 0], embeddings_3d[j, 0]],
                            y=[embeddings_3d[i, 1], embeddings_3d[j, 1]],
                            z=[embeddings_3d[i, 2], embeddings_3d[j, 2]],
                            mode="lines",
                            line=dict(color="rgba(255,255,255,0.3)", width=2),
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )

    # Add the main scatter plot
    fig.add_trace(
        go.Scatter3d(
            x=embeddings_3d[:, 0],
            y=embeddings_3d[:, 1],
            z=embeddings_3d[:, 2],
            mode="markers",
            marker=dict(
                size=12,
                color=colors,
                colorscale=color_scheme.lower(),
                opacity=0.8,
                line=dict(width=1, color="rgba(255,255,255,0.4)"),
                colorbar=dict(title=color_title),
            ),
            text=doc_previews,
            hovertemplate="<b>%{text}</b><br>"
            + f"{reduction_method} 1: %{{x:.3f}}<br>"
            + f"{reduction_method} 2: %{{y:.3f}}<br>"
            + f"{reduction_method} 3: %{{z:.3f}}<extra></extra>",
            showlegend=False,
        )
    )

    # Beautiful 3D layout with enhanced styling
    fig.update_layout(
        title=dict(
            text=f"Document Embeddings - {reduction_method} (3D)",
            x=0.5,
            font=dict(size=20),
        ),
        scene=dict(
            xaxis=dict(
                title=f"{reduction_method} Component 1",
                backgroundcolor="rgba(0,0,0,0)",
                gridcolor="rgba(255,255,255,0.2)",
                showbackground=True,
                zerolinecolor="rgba(255,255,255,0.3)",
            ),
            yaxis=dict(
                title=f"{reduction_method} Component 2",
                backgroundcolor="rgba(0,0,0,0)",
                gridcolor="rgba(255,255,255,0.2)",
                showbackground=True,
                zerolinecolor="rgba(255,255,255,0.3)",
            ),
            zaxis=dict(
                title=f"{reduction_method} Component 3",
                backgroundcolor="rgba(0,0,0,0)",
                gridcolor="rgba(255,255,255,0.2)",
                showbackground=True,
                zerolinecolor="rgba(255,255,255,0.3)",
            ),
            bgcolor="rgba(0,0,0,0.05)",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5)),
        ),
        showlegend=False,
        height=700,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=50, b=0),
    )

    st.plotly_chart(fig, use_container_width=True)

    # Add some cool stats about the 3D space
    st.markdown("### 3D Space Analytics")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        spread_x = np.std(embeddings_3d[:, 0])
        st.metric("X-Axis Spread", f"{spread_x:.3f}")

    with col2:
        spread_y = np.std(embeddings_3d[:, 1])
        st.metric("Y-Axis Spread", f"{spread_y:.3f}")

    with col3:
        spread_z = np.std(embeddings_3d[:, 2])
        st.metric("Z-Axis Spread", f"{spread_z:.3f}")

    with col4:
        # Calculate total variance explained
        total_variance = np.var(embeddings_3d, axis=0).sum()
        st.metric("Total Variance", f"{total_variance:.3f}")

    # Show clustering info if enabled
    if show_clusters and len(st.session_state.embeddings) >= 3:
        st.markdown("### Cluster Analysis")
        cluster_info = {}
        for i, label in enumerate(cluster_labels):
            if label not in cluster_info:
                cluster_info[label] = []
            cluster_info[label].append(i)

        for cluster_id, doc_indices in cluster_info.items():
            with st.expander(f"Cluster {cluster_id} ({len(doc_indices)} documents)"):
                for idx in doc_indices:
                    st.caption(
                        f"Doc {idx + 1}: {st.session_state.documents[idx][:100]}..."
                    )


def display_collection_info(collection_info):
    """Display collection information in a clean format"""
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Documents", collection_info["count"])

    with col2:
        embedding_model = collection_info.get("metadata", {}).get(
            "embedding_model", "Unknown"
        )
        st.caption(f"Embedding Model: {embedding_model}")

    # Document browser
    if (
        hasattr(st.session_state, "documents")
        and st.session_state.documents is not None
        and len(st.session_state.documents) > 0
    ):
        st.write("**Document Browser**")
        selected_doc = st.selectbox(
            "Select document to view",
            range(len(st.session_state.documents)),
            format_func=lambda x: f"Document {x + 1}: {st.session_state.documents[x][:50]}...",
        )

        if selected_doc is not None:
            st.text_area(
                f"Document {selected_doc + 1}",
                st.session_state.documents[selected_doc],
                height=150,
                disabled=True,
            )


def display_collection_info_bottom(collection_info):
    """Display collection information and document browser at the bottom"""
    # Collection metrics in a row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Documents", collection_info["count"])

    with col2:
        embedding_model = collection_info.get("metadata", {}).get(
            "embedding_model", "Unknown"
        )
        st.metric(
            "Embedding Model",
            embedding_model.split("/")[-1]
            if "/" in embedding_model
            else embedding_model,
        )

    with col3:
        if (
            hasattr(st.session_state, "embeddings")
            and st.session_state.embeddings is not None
            and len(st.session_state.embeddings) > 0
        ):
            dimensions = len(st.session_state.embeddings[0])
            st.metric("Embedding Dimensions", dimensions)

    with col4:
        if (
            hasattr(st.session_state, "documents")
            and st.session_state.documents is not None
            and len(st.session_state.documents) > 0
        ):
            avg_length = sum(len(doc) for doc in st.session_state.documents) // len(
                st.session_state.documents
            )
            st.metric("Avg Document Length", f"{avg_length} chars")

    st.markdown("---")

    # Document browser section
    if st.session_state.documents and len(st.session_state.documents) > 0:
        st.subheader("Document Browser")

        # Search functionality
        search_term = st.text_input(
            "Search documents", placeholder="Enter keywords to filter documents..."
        )

        # Filter documents based on search
        filtered_docs = []
        if search_term:
            for i, doc in enumerate(st.session_state.documents):
                if search_term.lower() in doc.lower():
                    filtered_docs.append((i, doc))
            if len(filtered_docs) == 0:
                st.info(f"No documents found containing '{search_term}'")
                return
        else:
            filtered_docs = [
                (i, doc) for i, doc in enumerate(st.session_state.documents)
            ]

        # Document selection
        if len(filtered_docs) > 0:
            col_select, col_info = st.columns([1, 3])

            with col_select:
                if search_term:
                    st.caption(f"Found {len(filtered_docs)} documents")

                selected_idx = st.selectbox(
                    "Select document",
                    range(len(filtered_docs)),
                    format_func=lambda x: f"Doc {filtered_docs[x][0] + 1}: {filtered_docs[x][1][:60]}...",
                    key="doc_selector",
                )

            with col_info:
                if selected_idx is not None and selected_idx >= 0:
                    doc_index, selected_doc = filtered_docs[selected_idx]

                    # Document stats
                    doc_stats_col1, doc_stats_col2, doc_stats_col3 = st.columns(3)
                    with doc_stats_col1:
                        st.caption(f"Document ID: {doc_index + 1}")
                    with doc_stats_col2:
                        st.caption(f"Length: {len(selected_doc)} characters")
                    with doc_stats_col3:
                        word_count = len(selected_doc.split())
                        st.caption(f"Words: {word_count}")

        # Display selected document
        try:
            if (
                len(filtered_docs) > 0
                and "selected_idx" in locals()
                and selected_idx is not None
                and selected_idx >= 0
                and selected_idx < len(filtered_docs)
            ):
                doc_index, selected_doc = filtered_docs[selected_idx]

                # Highlight search terms if searching
                display_doc = selected_doc
                if search_term:
                    # Simple highlighting (you could make this more sophisticated)
                    display_doc = selected_doc.replace(
                        search_term, f"**{search_term}**"
                    )

                st.text_area(
                    f"Document {doc_index + 1} Content",
                    selected_doc,
                    height=200,
                    disabled=True,
                    key="doc_content",
                )

                # Additional document actions
                col_actions1, col_actions2 = st.columns(2)
                with col_actions1:
                    if st.button("Copy to Clipboard", key="copy_doc"):
                        st.success(
                            "Document copied! (Use Ctrl+C to copy from the text area)"
                        )

                with col_actions2:
                    if st.button("Show Similar Documents", key="similar_docs"):
                        show_similar_documents(doc_index)
        except Exception as e:
            st.error(f"Error displaying document: {str(e)}")
            st.info("Please try refreshing or processing documents again.")


def show_similar_documents(doc_index):
    """Show documents similar to the selected one"""
    try:
        if len(st.session_state.embeddings) > 1 and doc_index < len(
            st.session_state.embeddings
        ):
            from sklearn.metrics.pairwise import cosine_similarity

            # Ensure embeddings are numpy arrays
            embeddings_array = np.array(st.session_state.embeddings)

            # Calculate similarities
            target_embedding = embeddings_array[doc_index].reshape(1, -1)
            similarities = cosine_similarity(target_embedding, embeddings_array)[0]

            # Get top 3 similar documents (excluding the document itself)
            similar_indices = np.argsort(similarities)[::-1][1:4]  # Skip first (itself)

            st.subheader(f"Documents Similar to Document {doc_index + 1}")

            for i, sim_idx in enumerate(similar_indices):
                if sim_idx < len(st.session_state.documents):
                    similarity_score = similarities[sim_idx]
                    with st.expander(
                        f"Similar Doc {i + 1}: {similarity_score:.3f} similarity"
                    ):
                        st.write(f"**Document {sim_idx + 1}**")
                        doc_preview = st.session_state.documents[sim_idx][:300]
                        if len(st.session_state.documents[sim_idx]) > 300:
                            doc_preview += "..."
                        st.write(doc_preview)
                        st.caption(f"Similarity Score: {similarity_score:.4f}")
        else:
            st.info("Not enough documents to show similarities.")
    except Exception as e:
        st.error(f"Error calculating similarities: {str(e)}")
        st.info("Please try again or process documents first.")


def retrieval_testing_tab():
    st.header("Retrieval Testing")

    collection_info = st.session_state.vector_store.get_collection_info()
    if not collection_info["exists"]:
        st.info("Process documents first to test retrieval.")
        return

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Search Query")

        query = st.text_input(
            "Enter your search query", placeholder="What would you like to search for?"
        )

        # Retrieval parameters
        k = st.slider("Number of results", 1, 10, DEFAULT_RETRIEVAL_K)

        if st.button("Search", type="primary") and query:
            try:
                search_results = st.session_state.vector_store.query(
                    query_text=query, n_results=k
                )
                st.session_state.search_results = search_results
            except Exception as e:
                st.error(f"Search error: {e}")

    with col2:
        st.subheader("Search Results")

        if hasattr(st.session_state, "search_results"):
            results = st.session_state.search_results

            for i, (doc, distance) in enumerate(
                zip(results["documents"][0], results["distances"][0])
            ):
                similarity = 1 - distance
                similarity_clamped = max(0.0, min(1.0, similarity))

                with st.expander(f"Result {i + 1} - Similarity: {similarity:.2f}"):
                    st.write(doc)
                    st.progress(similarity_clamped)
                    st.caption(f"Distance: {distance:.3f}")


def rag_pipeline_tab(llm_provider, selected_llm_model: str):
    st.header("RAG Pipeline")

    collection_info = st.session_state.vector_store.get_collection_info()
    if not collection_info["exists"]:
        st.info("Process documents first to use the RAG pipeline.")
        return

    if not llm_provider or not selected_llm_model:
        st.warning("Configure an LLM provider in the sidebar to continue.")
        return

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Ask a Question")

        user_question = st.text_area(
            "Question about your documents",
            placeholder="What would you like to know?",
            height=100,
        )

        # RAG parameters
        with st.expander("Advanced Settings"):
            retrieval_k = st.slider("Documents to retrieve", 1, 5, DEFAULT_RETRIEVAL_K)
            temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
            max_tokens = st.slider("Max Tokens", 100, 2000, 1000, 100)

        if st.button("Generate Answer", type="primary") and user_question:
            generate_rag_response(
                user_question,
                retrieval_k,
                llm_provider,
                selected_llm_model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

    with col2:
        st.subheader("Generated Response")

        if hasattr(st.session_state, "rag_response"):
            response_data = st.session_state.rag_response

            st.write("**Answer**")
            st.write(response_data["answer"])

            st.write("**Source Context**")
            for i, doc in enumerate(response_data["retrieved_docs"]):
                with st.expander(f"Source {i + 1}"):
                    st.write(doc)

            st.caption(f"Generated using {llm_provider.name} - {selected_llm_model}")


def generate_rag_response(
    question: str, k: int, llm_provider, model_name: str, **kwargs
):
    """Generate RAG response using retrieved context"""

    try:
        # Retrieve relevant documents
        search_results = st.session_state.vector_store.query(
            query_text=question, n_results=k
        )

        retrieved_docs = search_results["documents"][0]

        if not retrieved_docs:
            st.warning("No relevant documents found for your query.")
            return

        context = "\n\n".join(retrieved_docs)

        # Create prompt
        prompt = f"""Based on the following context, please answer the question.
        
Context:
{context}

Question: {question}

Answer:"""

        # Generate response using the provider
        with st.spinner("Generating response..."):
            answer = llm_provider.generate_response(prompt, model_name, **kwargs)

            st.session_state.rag_response = {
                "retrieved_docs": retrieved_docs,
                "answer": answer,
                "context": context,
            }

    except Exception as e:
        st.error(f"Error during RAG generation: {str(e)}")


if __name__ == "__main__":
    main()
