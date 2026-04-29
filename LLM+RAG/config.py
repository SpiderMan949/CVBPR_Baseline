DATA_PATH = "data/all_data.xlsx"
SHEET_NAME = 0

COL_LABEL = "label"  # 0=invalid, 1=valid
COL_TITLE = "title"
COL_DESCRIPTION = "description"

TEST_SIZE = 0.2
RANDOM_SEED = 42

OPENAI_API_KEY = "XXXXX"
DEEPSEEK_API_KEY = "XXXXX"
OPENAI_MODEL = "gpt-4o"
DEEPSEEK_MODEL = "deepseek-chat"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

ROBERTA_MODEL_NAME = "roberta-base"
ROBERTA_LR = 2e-5
ROBERTA_WEIGHT_DECAY = 0.01
ROBERTA_EPOCHS = 3
ROBERTA_BATCH_SIZE = 16
ROBERTA_MAX_LEN = 512
ROBERTA_OUTPUT_DIR = "outputs/roberta_finetuned"

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
RAG_TOP_K = 3
RAG_SIMILARITY_THRESHOLD = 0.8
RAG_KNOWLEDGE_BASE_PATH = "data/rag_knowledge_base.json"

OUTPUT_DIR = "outputs"
