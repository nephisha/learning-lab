"""
Sample documents for testing the RAG Learning Playground
"""

SAMPLE_DOCUMENTS = {
    "machine_learning": """
Machine learning is a subset of artificial intelligence that focuses on the development of algorithms and statistical models that enable computer systems to improve their performance on a specific task through experience, without being explicitly programmed.

There are three main types of machine learning: supervised learning, unsupervised learning, and reinforcement learning. Supervised learning uses labeled training data to learn a mapping from inputs to outputs. Common supervised learning tasks include classification and regression.

Unsupervised learning finds hidden patterns in data without labeled examples. Clustering and dimensionality reduction are common unsupervised learning techniques. Reinforcement learning involves an agent learning to make decisions by taking actions in an environment to maximize cumulative reward.

Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers to model and understand complex patterns in data. Deep learning has achieved remarkable success in areas like computer vision, natural language processing, and speech recognition.
""",
    "python_programming": """
Python is a high-level, interpreted programming language known for its simplicity and readability. It was created by Guido van Rossum and first released in 1991. Python's design philosophy emphasizes code readability with its notable use of significant whitespace.

Python supports multiple programming paradigms, including procedural, object-oriented, and functional programming. It has a comprehensive standard library and a vast ecosystem of third-party packages available through the Python Package Index (PyPI).

Key features of Python include dynamic typing, automatic memory management, and a simple syntax that makes it an excellent choice for beginners. Python is widely used in web development, data science, artificial intelligence, scientific computing, and automation.

Popular Python frameworks include Django and Flask for web development, NumPy and Pandas for data analysis, TensorFlow and PyTorch for machine learning, and Matplotlib for data visualization.
""",
    "climate_change": """
Climate change refers to long-term shifts in global or regional climate patterns, primarily attributed to increased levels of greenhouse gases in the atmosphere due to human activities since the mid-20th century.

The primary greenhouse gases include carbon dioxide (CO2), methane (CH4), nitrous oxide (N2O), and fluorinated gases. Carbon dioxide is the most significant contributor, mainly from burning fossil fuels like coal, oil, and natural gas.

Effects of climate change include rising global temperatures, melting ice caps and glaciers, rising sea levels, changes in precipitation patterns, and more frequent extreme weather events. These changes have significant impacts on ecosystems, agriculture, water resources, and human health.

Mitigation strategies include transitioning to renewable energy sources, improving energy efficiency, protecting and restoring forests, and developing carbon capture technologies. Adaptation measures involve building resilient infrastructure and developing climate-resistant agricultural practices.
""",
    "blockchain_technology": """
Blockchain is a distributed ledger technology that maintains a continuously growing list of records, called blocks, which are linked and secured using cryptography. Each block contains a cryptographic hash of the previous block, a timestamp, and transaction data.

The key characteristics of blockchain include decentralization, transparency, immutability, and security. Once data is recorded in a blockchain, it becomes extremely difficult to alter or delete, making it ideal for applications requiring trust and verification.

Bitcoin, the first and most well-known cryptocurrency, introduced blockchain technology to the world in 2008. Since then, blockchain has found applications beyond cryptocurrencies, including supply chain management, digital identity verification, smart contracts, and decentralized finance (DeFi).

Different types of blockchain networks exist: public blockchains (open to everyone), private blockchains (restricted access), and consortium blockchains (controlled by a group of organizations). Each type offers different levels of decentralization, security, and control.
""",
}


def get_sample_document(topic: str) -> str:
    """Get a sample document by topic"""
    return SAMPLE_DOCUMENTS.get(topic, "")


def get_all_topics() -> list:
    """Get all available sample document topics"""
    return list(SAMPLE_DOCUMENTS.keys())


if __name__ == "__main__":
    # Print all sample documents
    for topic, content in SAMPLE_DOCUMENTS.items():
        print(f"\n=== {topic.upper().replace('_', ' ')} ===")
        print(content)
