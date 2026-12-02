import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Optional, Tuple

import polars as pl
import torch
from tqdm import tqdm

# Ensure repository root resolves when invoking phenowalk.py from any working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PhenoWalk.model.llm import get_model, test_model
from PhenoWalk.src.graph import TextToOntoGraph
from PhenoWalk.src.utils import (
    check_run_settings,
    delete_backup_chunks,
    file_sha256,
    find_backup_chunks,
    get_or_create_embeddings,
    get_unique_descriptions,
    is_valid_description,
    load_ontology_nodes,
    merge_backups,
    save_backup_chunk,
    save_run_settings,
    setup_logging,
)

# --- Global Constants ---
DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent / "config"
DEFAULT_LLM_CONFIG_FILE = DEFAULT_CONFIG_DIR / "llm.json"
DEFAULT_RAG_CONFIG_FILE = DEFAULT_CONFIG_DIR / "rag.json"
DEFAULT_CHOICE_LLM_FILE = DEFAULT_CONFIG_DIR / "choice_llm.json"
DEFAULT_CHOICE_RAG_FILE = DEFAULT_CONFIG_DIR / "choice_rag.json" 

logger = setup_logging()

def replace_placeholders(text: str, key: str, value: str) -> str:
    """
    Description:
    Helper to replace placeholders in format {key}, ${key}, {KEY}, ${KEY}.

    Args:
        text (str): The input text containing placeholders.
        key (str): The placeholder key to match (e.g. 'model').
        value (str): The value to substitute the placeholder with.

    Returns:
        str: The text with all matched placeholders replaced by the value.
    """
    for placeholder in (f"{{{key}}}", f"${{{key}}}", f"{{{key.upper()}}}", f"${{{key.upper()}}}"):
        text = text.replace(placeholder, str(value))
    return text

def arg_parser() -> argparse.Namespace:
    """
    Description:
    Parses command-line arguments for the Text to Onto LLM Classifier.

    Args:
        None

    Returns:
        argparse.Namespace: The parsed command-line arguments namespace.
    """
    parser = argparse.ArgumentParser(description="PhenoWalk: Text to Ontology LLM Classifier")

    # --- File I/O & Columns ---
    parser.add_argument("--input_file", required=True, help="Path to input TSV/CSV file.")
    parser.add_argument("--separator", default=None, help="Field separator for input file (defaults to auto-detection from extension).")
    parser.add_argument("--output_file", required=True, help="Path to output CSV file.")
    parser.add_argument("--reasoning_file", required=True, help="Path to output JSON file for reasoning.")
    parser.add_argument("--target_column", default="TOXICOLOGICAL_EFFECT", help="Column name containing the text to process.")
    parser.add_argument("--std_column", default=None, help="Column name containing the standardized text.")

    # --- LLM Configuration ---
    parser.add_argument("--model", default=None, help="Name of LLM model to override or specify model.")
    parser.add_argument("--model_config", default=None, help="Path to model config JSON file (optional).")
    parser.add_argument("--base_url", help="Base URL for the LLM API. Overrides value in model_config if provided.")
    parser.add_argument("--system_prompt_file", default=None, help="Path to the system prompt text file.")

    # --- Execution Logic & Consensus ---
    parser.add_argument("--mode", type=int, default=None, choices=[1, 2], help="Execution mode: 1 for individual verification, 2 for batch selection (default: 1 unless set in llm_config).")
    parser.add_argument("--consensus_runs", type=int, default=None, help="Number of runs for majority voting consensus (default: 3 unless set in llm_config).")
    parser.add_argument("--num_backups", type=int, default=4, help="Number of backups to save during processing (0 to disable).")
    parser.add_argument("--no_resume", action="store_true", help="Delete backup chunks left by an earlier run with the same output paths and start again. By default the run resumes from them.")
    parser.add_argument("--ontology_definitions", action="store_true", default=None, help="Use node definitions from DB in prompts.")
    parser.add_argument("--context_ontology", default="", help="Context information about the ontology to use in prompts.")
    parser.add_argument("--context_ontology_file", default=None, help="Path to text file containing context information about the ontology.")

    # --- Embedding & Database Configuration ---
    parser.add_argument("--rag_config", default=None, help="Path to RAG configuration JSON file (defaults to PhenoWalk/config/rag.json).")
    parser.add_argument("--embeddings_model_id", default="qwen", help="Identifier for the model configuration in RAG config (e.g., qwen, nemotron)")
    parser.add_argument("--ontology_embedding_db", required=True, help="Path to ontology embeddings database.")
    parser.add_argument("--target_embedding_db", default="", help="Path to save embedding database for target column.")
    parser.add_argument("--global_definitions_db", default=None, help="Path to global definitions database (URI to definition).")

    # --- Debugging ---
    parser.add_argument("--debug_rows", type=int, nargs='+', help="Specific row indices to process for debugging.")
    parser.add_argument("--random_debug_rows", type=int, nargs='?', const=10, default=None, help="Number of random rows to process for debugging (default 10 if flag used without value).")
    parser.add_argument("--seed", type=int, default=43, help="Random seed for reproducibility.")

    # --- Environment & Orchestration ---
    parser.add_argument("--hf_home", default=None, help="HuggingFace cache directory.")
    parser.add_argument("--hf_transfer", default=None, help="Enable/disable HF transfer (0 or 1).")
    parser.add_argument("--llm_config", default=None, help="Path to llm_config.json configuration file.")
    parser.add_argument("--descriptions_concurrency", type=int, default=5, help="Number of descriptions to process in parallel.")

    return parser.parse_args()

def load_llm_config(args: argparse.Namespace) -> None:
    """
    Description:
    Loads configuration from llm_config and resolves dynamic model, mode, consensus, output paths, and prompt files.

    Args:
        args (argparse.Namespace): The parsed command-line arguments to be modified in-place.

    Returns:
        None
    """
    if not args.llm_config and DEFAULT_CHOICE_LLM_FILE.exists():
        args.llm_config = str(DEFAULT_CHOICE_LLM_FILE)

    if not args.llm_config or not os.path.exists(args.llm_config):
        if args.mode is None:
            args.mode = 1
        if args.consensus_runs is None:
            args.consensus_runs = 3
        if args.ontology_definitions is None:
            args.ontology_definitions = False
        return

    logger.info(f"Loading configuration from llm_config: {args.llm_config}")
    with open(args.llm_config, 'r', encoding='utf-8') as jf:
        best_config = json.load(jf)
    
    model = args.model if getattr(args, 'model', None) else best_config.get("model")
    if model:
        args.model = model
    
    if args.mode is None:
        args.mode = best_config.get("mode", 1)
    if args.consensus_runs is None:
        args.consensus_runs = best_config.get("consensus_runs", 3)
    if args.ontology_definitions is None:
        args.ontology_definitions = best_config.get("ontology_definitions", False)

    # Replace placeholders in filenames
    for attr in ('output_file', 'reasoning_file'):
        val = getattr(args, attr)
        if val and model:
            setattr(args, attr, replace_placeholders(val, "model", model))

    if args.system_prompt_file:
        args.system_prompt_file = replace_placeholders(args.system_prompt_file, "mode", str(args.mode))

    if args.ontology_definitions is None:
        args.ontology_definitions = False

def load_rag_config(args: argparse.Namespace) -> dict:
    """
    Description:
    Loads RAG configuration from a JSON file and resolves EMBED_DIR placeholders in args.

    Args:
        args (argparse.Namespace): The command-line arguments namespace to be modified in-place.

    Returns:
        dict: The loaded RAG configuration dictionary.
    """
    if not args.rag_config:
        rag_config_path = str(DEFAULT_CHOICE_RAG_FILE) if DEFAULT_CHOICE_RAG_FILE.exists() else str(DEFAULT_RAG_CONFIG_FILE)
    else:
        rag_config_path = args.rag_config
    if not os.path.exists(rag_config_path):
        raise FileNotFoundError(f"RAG config file not found: {rag_config_path}")
    logger.info(f"Loading RAG configuration from: {rag_config_path}")
    with open(rag_config_path, 'r', encoding='utf-8') as f:
        rag_config = json.load(f)
    rag_config.pop("_comment", None)
    if "reranker_prompt" in rag_config and rag_config["reranker_prompt"]:
        p = os.path.expandvars(str(rag_config["reranker_prompt"]))
        if not os.path.isabs(p):
            # Resolve relative to rag_config file directory
            candidate = (Path(rag_config_path).parent / p).resolve()
            if candidate.exists():
                p = str(candidate)
        rag_config["reranker_prompt"] = p

    embedding_model_name = rag_config.get("embedding_model", "").lower()
    if "kalm" in embedding_model_name:
        embed_dir = "kalm"
    elif "qwen" in embedding_model_name:
        embed_dir = "qwen"
    elif "nemotron" in embedding_model_name:
        embed_dir = "nemotron"
    elif "harrier" in embedding_model_name:
        embed_dir = "harrier"
    else:
        embed_dir = args.embeddings_model_id or "qwen"

    for attr in ('ontology_embedding_db', 'target_embedding_db'):
        val = getattr(args, attr)
        if val:
            resolved_val = replace_placeholders(val, "embed_dir", embed_dir)
            setattr(args, attr, resolved_val)
            logger.info(f"Resolved {attr} path: {resolved_val}")

    return rag_config

def init_env(args: argparse.Namespace) -> None:
    """
    Description:
    Initializes environment variables, random seeds, and logging configuration.

    Args:
        args (argparse.Namespace): The command-line arguments containing configuration parameters.

    Returns:
        None
    """
    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if args.system_prompt_file is None:
        args.system_prompt_file = f"config/prompts/system_prompt_{args.mode}.txt"

    # --- Set Environment Variables if provided ---
    if args.hf_home:
        os.environ["HF_HOME"] = args.hf_home
    if args.hf_transfer is not None:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = str(args.hf_transfer)

def load_input_data(input_file: str, separator: Optional[str] = None) -> pl.DataFrame:
    """
    Description:
    Loads input TSV or CSV file using Polars, raising an error if it doesn't exist.

    Args:
        input_file (str): Path to the input tabular file.
        separator (Optional[str]): Field delimiter. Auto-detected from extension if None.

    Returns:
        pl.DataFrame: The loaded dataset as a Polars DataFrame.
    """
    if not os.path.exists(input_file):
        logger.error(f"Input file not found: {input_file}")
        logger.error(f"Current working directory: {os.getcwd()}")
        raise FileNotFoundError(f"Input file not found: {input_file}")
    if separator is None:
        if input_file.endswith('.tsv') or input_file.endswith('.txt'):
            separator = '\t'
        elif input_file.endswith('.csv'):
            separator = ','
        else:
            separator = '\t'
    return pl.read_csv(input_file, separator=separator, ignore_errors=True, quote_char=None)

def init_llm(args: argparse.Namespace) -> Tuple[Any, int]:
    """
    Description:
    Initializes and returns the LLM model and test retries config.

    Args:
        args (argparse.Namespace): The command-line arguments containing configuration.

    Returns:
        Tuple[Any, int]: A tuple containing the initialized LLM client object and the maximum number of retries.
    """
    model_config = {}
    default_model_file = DEFAULT_CONFIG_DIR / "models" / f"{args.model}.json" if args.model else None
    resolved_from_named_preset = False
    if args.model_config and args.model_config != "placeholder":
        config_path = args.model_config
    elif default_model_file and default_model_file.exists():
        config_path = str(default_model_file)
        resolved_from_named_preset = True
    else:
        config_path = str(DEFAULT_LLM_CONFIG_FILE)
    if os.path.exists(config_path):
        logger.info(f"Loading model configuration from: {config_path}")
        with open(config_path, 'r', encoding='utf-8') as f:
            model_config = json.load(f)
    elif args.model:
        logger.info(f"Creating default OpenAI-compatible config for model: {args.model}")
        model_config = {
            "model": args.model,
            "model_provider": "openai",
            "api_key": "EMPTY",
            "temperature": 0.1,
            "max_tokens": 4096,
            "top_p": 0.8,
            "timeout": 300,
            "max_retries": 3,
            "max_concurrency": 50,
        }
    else:
        raise ValueError("Either a valid --model_config or --model must be provided.")

    model_config.pop("_comment", None)
    # Keep the served model name from a matched preset (e.g. *-thinking.json -> served base model)
    # unless the user explicitly supplied a separate --model_config.
    if args.model and not (resolved_from_named_preset and model_config.get("model")):
        model_config["model"] = args.model

    max_concurrency = model_config.pop("max_concurrency", 10)

    if args.base_url:
        model_config["base_url"] = args.base_url
        logger.info(f"Overriding base_url from CLI: {args.base_url}")

    logger.info("Configured LLM parameters:")
    logger.info(f"  max_concurrency: {max_concurrency}")
    for key, value in model_config.items():
        if key != "api_key":
            logger.info(f"  {key}: {value}")

    llm = get_model(**model_config)

    test_retries = model_config.get("max_retries", 3)
    if not test_model(llm, max_retries=test_retries):
        raise RuntimeError("Model connectivity test failed. Please check your configuration.")

    args.max_concurrency = max_concurrency
    return llm, test_retries

def extract_rag_params(rag_config: dict) -> dict:
    """
    Description:
    Extracts RAG and Reranker parameters from the config block.

    Args:
        rag_config (dict): The loaded RAG configuration dictionary.

    Returns:
        dict: A dictionary of RAG parameters including embedding and reranker model configurations.
    """
    return {
        "embedding_model": rag_config.get("embedding_model", "Qwen/Qwen3-Embedding-8B"),
        "top_k_rag": rag_config.get("top_k_rag", 15),
        "threshold_rag": rag_config.get("threshold_rag", 0.5),
        "reranker_model": rag_config.get("reranker_model", "Qwen/Qwen3-Reranker-8B"),
        "threshold_reranker": rag_config.get("threshold_reranker", 0.0),
        "top_k_reranker": rag_config.get("top_k_reranker"),
        "reranker_batch_size": rag_config.get("reranker_batch_size", 32),
        "reranker_prompt_file": rag_config.get("reranker_prompt")
    }

def init_graph(args: argparse.Namespace, categories: list, test_retries: int, rag_params: dict) -> TextToOntoGraph:
    """
    Description:
    Initializes the TextToOntoGraph pipeline object.

    Args:
        args (argparse.Namespace): The command-line arguments configuration.
        categories (list): List of category names from the ontology.
        test_retries (int): Number of retries for testing connectivity.
        rag_params (dict): Dictionary containing the extracted RAG parameters.

    Returns:
        TextToOntoGraph: The initialized TextToOntoGraph pipeline instance.
    """
    ontology_db_path = args.ontology_embedding_db
    if not os.path.exists(ontology_db_path):
        logger.warning(f"Ontology DB not found at {ontology_db_path}. Please ensure you ran process_ontology or check the path.")

    context_onto = args.context_ontology
    if getattr(args, "context_ontology_file", None) and os.path.exists(args.context_ontology_file):
        with open(args.context_ontology_file, "r", encoding="utf-8") as f:
            context_onto = f.read()

    return TextToOntoGraph(
        categories,
        ontology_db=ontology_db_path,
        embedding_model_name=rag_params["embedding_model"],
        input_db=args.target_embedding_db,
        top_k_rag=rag_params["top_k_rag"],
        system_prompt_path=args.system_prompt_file,
        threshold_rag=rag_params["threshold_rag"],
        reranker_model_name=rag_params["reranker_model"],
        threshold_reranker=rag_params["threshold_reranker"],
        mode=args.mode,
        consensus_runs=args.consensus_runs,
        ontology_definitions=args.ontology_definitions,
        max_concurrency=args.max_concurrency,
        max_retries=test_retries,
        context_ontology=context_onto,
        reranker_prompt_file=rag_params["reranker_prompt_file"],
        reranker_batch_size=rag_params["reranker_batch_size"],
        global_definitions_db=args.global_definitions_db,
        top_k_reranker=rag_params["top_k_reranker"]
    )

def setup_target_schema_and_embeddings(
    df: pl.DataFrame,
    categories: list,
    target_column: str,
    std_column: Optional[str],
    embedding_model: str,
    target_embedding_db: str,
    use_std: bool
) -> dict:
    """
    Description:
    Determines target schema and ensures embeddings exist for target and standard columns.

    Args:
        df (pl.DataFrame): Input dataset DataFrame.
        categories (list): List of ontology categories.
        target_column (str): Name of the column containing the raw description.
        std_column (Optional[str]): Name of the column containing the standardized description.
        embedding_model (str): Name or identifier of the embedding model.
        target_embedding_db (str): Path to the target embedding database.
        use_std (bool): Whether to generate embeddings for the standardized column as well.

    Returns:
        dict: A dictionary mapping column names to their Polars types representing the output schema.
    """
    target_schema = dict(df.schema)
    for cat in categories:
        target_schema[cat] = pl.Float64

    unique_descs = df.select(target_column).unique().drop_nulls().to_series().to_list()
    unique_descs = [d for d in unique_descs if is_valid_description(d)]
    logger.info(f"Checking embeddings for target column '{target_column}' ({len(unique_descs)} unique texts)...")
    get_or_create_embeddings(unique_descs, embedding_model, target_embedding_db, return_vectors=False)

    if use_std and std_column:
        unique_stds = df.select(std_column).unique().drop_nulls().to_series().to_list()
        unique_stds = [d for d in unique_stds if is_valid_description(d)]
        logger.info(f"Checking embeddings for standardized column '{std_column}' ({len(unique_stds)} unique texts)...")
        get_or_create_embeddings(unique_stds, embedding_model, target_embedding_db, return_vectors=False)

    return target_schema

def run_inference(
    args: argparse.Namespace,
    df: pl.DataFrame,
    categories: list,
    target_schema: dict,
    graph: TextToOntoGraph,
    llm: Any,
    use_std: bool
) -> None:
    """
    Description:
    Executes the concurrent description classification flow.

    Args:
        args (argparse.Namespace): Command-line arguments namespace.
        df (pl.DataFrame): Input dataset DataFrame.
        categories (list): List of ontology categories.
        target_schema (dict): The output schema mapping.
        graph (TextToOntoGraph): The ontology graph pipeline helper.
        llm (Any): The initialized LLM client instance.
        use_std (bool): Whether to use standardized descriptions.

    Returns:
        None
    """
    if args.debug_rows is None and args.random_debug_rows is not None:
        rng = random.Random(args.seed)
        n = min(args.random_debug_rows, len(df))
        args.debug_rows = sorted(rng.sample(range(len(df)), n))
        logger.info(f"Selected {len(args.debug_rows)} random rows for debugging: {args.debug_rows}")

    unique_descriptions, seen_descriptions = get_unique_descriptions(df, args.target_column, args.debug_rows)

    desc_to_std = {}
    if use_std and args.std_column:
        mapping_df = df.select([args.target_column, args.std_column]).drop_nulls().group_by(args.target_column, maintain_order=True).agg(pl.col(args.std_column).first())
        desc_to_std = dict(zip(mapping_df[args.target_column], mapping_df[args.std_column]))

    description_cache = {}
    total_descs = len(unique_descriptions)
    num_backups = args.num_backups
    backup_interval = (total_descs + num_backups - 1) // num_backups if num_backups > 0 else total_descs + 1

    # Resume: skip descriptions already saved in backup chunks of an earlier run
    # with the same output paths. Descriptions that failed are not in any chunk,
    # so they run again. The chunks hold rows of the input and results of the
    # model, so the run stops if the input or a setting that decides the results
    # is different from the earlier run.
    pending = unique_descriptions
    next_backup_idx = 1
    if num_backups > 0:
        run_settings = {
            "input_sha256": file_sha256(args.input_file),
            "target_column": args.target_column,
            "std_column": args.std_column if use_std else None,
            "debug_rows": args.debug_rows,
            "model": args.model,
            "mode": args.mode,
            "consensus_runs": args.consensus_runs,
            "ontology_definitions": args.ontology_definitions,
            "ontology_embedding_db": args.ontology_embedding_db,
            "embeddings_model_id": args.embeddings_model_id,
            "system_prompt_file": args.system_prompt_file,
        }
        if args.no_resume:
            delete_backup_chunks(args.output_file, args.reasoning_file)
        else:
            done_chunks, done_descs = find_backup_chunks(args.output_file, args.reasoning_file)
            if done_chunks:
                check_run_settings(args.output_file, run_settings)
                pending = [d for d in unique_descriptions if d not in done_descs]
                next_backup_idx = done_chunks[-1] + 1
                logger.warning(
                    f"Resuming from {len(done_chunks)} backup chunk(s) {done_chunks}: "
                    f"{total_descs - len(pending)} of {total_descs} descriptions already done, "
                    f"{len(pending)} to process. Use --no_resume to start again."
                )
        save_run_settings(args.output_file, run_settings)

    def process_description(desc: str) -> Tuple[str, dict, str, list]:
        """
        Description:
        Processes a single description through the graph pipeline.

        Args:
            desc (str): The description text to process.

        Returns:
            Tuple[str, dict, str, list]: A tuple of (description, row result values, reasoning, selected categories).
        """
        std_desc = desc_to_std.get(desc) if use_std else None
        max_attempts = 3
        last_err = None
        for attempt in range(1, max_attempts + 1):
            try:
                row_result_values, reasoning, selected = graph.execute(llm, desc, std_desc=std_desc)
                return desc, row_result_values, reasoning, selected
            except Exception as e:
                last_err = e
                logger.warning(f"Attempt {attempt}/{max_attempts} failed for description '{desc}': {e}")
                if attempt < max_attempts:
                    time.sleep(1.0)
        raise RuntimeError(f"All {max_attempts} attempts failed for description '{desc}'. Last error: {last_err}")

    with ThreadPoolExecutor(max_workers=args.descriptions_concurrency) as executor:
        futures = {executor.submit(process_description, desc): desc for desc in pending}

        for idx, future in enumerate(tqdm(as_completed(futures), total=len(pending), smoothing=0.0)):
            desc = futures[future]
            try:
                desc_res, row_result_values, reasoning, selected = future.result()
                description_cache[desc_res] = (row_result_values, reasoning, selected)
            except Exception as e:
                logger.error(f"Error processing description '{desc[:50]}...': {e}")

            if num_backups > 0:
                is_fin = (idx + 1) == len(pending)
                # An empty chunk (every description in it failed) is not saved: with no
                # results, save_backup_chunk would write every input row instead.
                if ((idx + 1) % backup_interval == 0 or is_fin) and description_cache:
                    save_backup_chunk(df, description_cache, next_backup_idx,
                                    categories, args.target_column,
                                    args.output_file, args.reasoning_file,
                                    target_schema, is_final=is_fin,
                                    debug_rows=args.debug_rows, seen_descriptions=seen_descriptions)
                    description_cache.clear()
                    next_backup_idx += 1

    if num_backups > 0:
        merge_backups(args.output_file, args.reasoning_file, next_backup_idx - 1,
                    categories, args.target_column, target_schema)
    else:
        logger.info("Applying results to rows and saving...")
        save_backup_chunk(df, description_cache, 0, categories, args.target_column,
                         args.output_file, args.reasoning_file, target_schema,
                         is_final=True, debug_rows=args.debug_rows, seen_descriptions=seen_descriptions)
        out_path = Path(args.output_file)
        reason_path = Path(args.reasoning_file)
        
        backup_out_file = out_path.with_name(f"{out_path.stem}_0{out_path.suffix}")
        backup_reason_file = reason_path.with_name(f"{reason_path.stem}_0{reason_path.suffix}")
        
        os.rename(backup_out_file, out_path)
        os.rename(backup_reason_file, reason_path)

def main() -> None:
    """
    Description:
    The main execution entry point for the text-to-ontology script.

    Args:
        None

    Returns:
        None
    """
    args = arg_parser()

    rag_config = load_rag_config(args)

    load_llm_config(args)

    init_env(args)

    start_time = time.time()

    df = load_input_data(args.input_file, args.separator)

    if args.target_column not in df.columns:
        logger.error(f"Target column '{args.target_column}' not found in input columns: {df.columns}")
        raise KeyError(f"Target column '{args.target_column}' not found in input file '{args.input_file}'. Available columns: {df.columns}")

    rag_params = extract_rag_params(rag_config)

    llm, test_retries = init_llm(args)

    prefix = f"{Path(args.ontology_embedding_db).name.split('.')[0].upper()}:"
    logger.info(f"Using ontology prefix: {prefix}")
    nodes, categories = load_ontology_nodes(args.ontology_embedding_db, prefix=prefix)

    use_std = bool(args.std_column and args.std_column in df.columns)

    target_schema = setup_target_schema_and_embeddings(
        df, categories, args.target_column, args.std_column,
        rag_params["embedding_model"], args.target_embedding_db, use_std)

    graph = init_graph(args, categories, test_retries, rag_params)

    try:
        run_inference(args, df, categories, target_schema, graph, llm, use_std)
    finally:
        graph.close()

    logger.info(f"Total execution time: {time.time() - start_time:.2f}s")

if __name__ == "__main__":
    main()
