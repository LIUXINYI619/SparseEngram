"""The single configuration object of SparseEngram.

Field groups follow the order of the paper: language model and semantic encoder
(fixed across stages, Section 3.1), scene engram extraction (3.2), sparse
addresses and distributed writing (3.4), contextual cue priming (3.5),
recognition and sparse associative recall (3.6), multiple rounds and answer
generation (3.7).
"""

from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

CUE_PREPARATION_MODES = ("llm", "rule")
ENCODER_PROVIDERS = (None, "openai", "sentence-transformers", "nvembed", "hashing")
ENCODER_DEVICES = ("auto", "cpu", "cuda")
ENCODER_PRECISIONS = ("auto", "float32", "float16", "bfloat16")


@dataclass
class EngramConfig:
    # ------------------------------------------------------------------ language model
    llm_name: str = field(
        default="gpt-4o-mini",
        metadata={
            "help": "Chat model used for extraction, cue preparation, recognition, clue extraction and answering."
        },
    )
    llm_base_url: Optional[str] = field(
        default=None,
        metadata={
            "help": "OpenAI-compatible endpoint; None means the official OpenAI API."
        },
    )
    llm_api_key_env: Optional[str] = field(
        default=None,
        metadata={
            "help": "Environment variable that holds the LLM API key (default OPENAI_API_KEY)."
        },
    )
    llm_token_param: Optional[str] = field(
        default=None,
        metadata={
            "help": "'max_tokens' or 'max_completion_tokens'; inferred from the endpoint when None."
        },
    )
    llm_json_mode: bool = field(
        default=False,
        metadata={
            "help": "Request response_format=json_object for JSON-producing steps."
        },
    )
    temperature: Optional[float] = field(
        default=0.0,
        metadata={"help": "Sampling temperature; None omits the parameter."},
    )
    seed: Optional[int] = field(
        default=None,
        metadata={"help": "Sampling seed forwarded to the endpoint when set."},
    )
    max_retry_attempts: int = field(
        default=5, metadata={"help": "Client retries per request."}
    )
    llm_request_timeout: float = field(
        default=300.0, metadata={"help": "Seconds before a chat request times out."}
    )

    # ------------------------------------------------------------------ semantic encoder
    encoder_name: str = field(
        default="text-embedding-3-small", metadata={"help": "Semantic encoder Enc(.)."}
    )
    encoder_provider: Optional[str] = field(
        default=None,
        metadata={
            "help": "'openai', 'sentence-transformers' or 'hashing'; inferred from encoder_name when None."
        },
    )
    encoder_base_url: Optional[str] = field(
        default=None, metadata={"help": "OpenAI-compatible embedding endpoint."}
    )
    encoder_api_key_env: Optional[str] = field(
        default=None,
        metadata={"help": "Environment variable that holds the embedding API key."},
    )
    encoder_batch_size: int = field(
        default=32, metadata={"help": "Texts per embedding request."}
    )
    hashing_encoder_dim: int = field(
        default=1024, metadata={"help": "Dimension of the offline hashing encoder."}
    )
    encoder_device: str = field(
        default="auto",
        metadata={
            "help": "Local encoders: 'auto' (GPU when available), 'cuda' or 'cpu'."
        },
    )
    encoder_precision: str = field(
        default="auto",
        metadata={
            "help": "Local encoders: 'auto', 'float32', 'float16' or 'bfloat16'."
        },
    )
    encoder_max_length: Optional[int] = field(
        default=None,
        metadata={
            "help": "Local encoders: maximum input tokens; None keeps the model default."
        },
    )
    encoder_revision: Optional[str] = field(
        default=None,
        metadata={"help": "Local encoders: model revision (branch, tag or commit)."},
    )
    encoder_cache_dir: Optional[str] = field(
        default=None, metadata={"help": "Local encoders: model cache directory."}
    )
    encoder_local_files_only: bool = field(
        default=False,
        metadata={
            "help": "Local encoders: load only from local files, never download."
        },
    )
    encoder_trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": "sentence-transformers: allow model repositories to run custom code."
        },
    )
    encoder_query_instruction: Optional[str] = field(
        default=None,
        metadata={
            "help": "Instruction prepended to questions and clues (documents are encoded without it)."
        },
    )
    encoder_gpu_memory_gb: Optional[float] = field(
        default=None,
        metadata={
            "help": "NV-Embed-v2 with device 'auto': GPU memory for weights in GiB; None uses free memory minus headroom."
        },
    )

    # ------------------------------------------------------------------ storage and materials
    save_dir: str = field(
        default="outputs", metadata={"help": "Root directory for persisted memory."}
    )
    dataset: Optional[str] = field(
        default=None, metadata={"help": "Dataset label used by the experiment runner."}
    )
    chunk_token_size: Optional[int] = field(
        default=None,
        metadata={
            "help": "Split documents into passages of about this many tokens; None keeps one passage per document."
        },
    )

    # ------------------------------------------------------------------ four-field scene engrams (3.2)
    extraction_max_workers: int = field(
        default=8, metadata={"help": "Concurrent extraction requests."}
    )
    extraction_max_tokens: int = field(
        default=4096, metadata={"help": "Output tokens for one extraction request."}
    )
    use_scene_item: bool = field(
        default=True,
        metadata={
            "help": "Keep the scene item. False is the scene-removal ablation and changes stored memory."
        },
    )
    drop_ungrounded_scene_conditions: bool = field(
        default=True,
        metadata={"help": "Discard scene conditions that the passage does not state."},
    )
    strict_extraction_identity: bool = field(
        default=True,
        metadata={
            "help": "Bind stored memory to the extraction model. False records the producer per passage instead, so the remote model can be changed later."
        },
    )

    # ------------------------------------------------------------------ sparse addresses and SDM (3.4)
    address_dim: int = field(
        default=1024, metadata={"help": "Address dimensionality D."}
    )
    address_sparsity: int = field(
        default=32, metadata={"help": "Active coordinates s of every address."}
    )
    num_locations: int = field(
        default=4096, metadata={"help": "Number of storage locations M."}
    )
    activation_radius: Optional[int] = field(
        default=None,
        metadata={
            "help": "Hamming radius rho. None calibrates it so that a random address activates about target_activations locations."
        },
    )
    target_activations: int = field(
        default=48,
        metadata={"help": "Expected activated-location count used to calibrate rho."},
    )
    address_seed: int = field(
        default=7,
        metadata={
            "help": "Address initialization seed (projection and location addresses)."
        },
    )
    rebuild_addresses_if_changed: bool = field(
        default=False,
        metadata={
            "help": "Rewrite every stored engram when the address configuration differs from the stored one."
        },
    )

    # ------------------------------------------------------------------ contextual cue priming (3.5)
    enable_cue_priming: bool = field(
        default=True,
        metadata={"help": "False sets the priming adjustment to zero (ablation)."},
    )
    priming_weight: float = field(
        default=0.2, metadata={"help": "Priming weight lambda."}
    )
    cue_preparation: str = field(
        default="llm",
        metadata={
            "help": "'llm' prepares cues with the language model and verifies them against the question; 'rule' uses deterministic patterns only."
        },
    )
    candidate_budget: int = field(
        default=24, metadata={"help": "Candidate budget K for semantic selection."}
    )

    # ------------------------------------------------------------------ recognition (3.6)
    enable_recognition: bool = field(
        default=True,
        metadata={
            "help": "False passes the leading candidates through without the language model (ablation)."
        },
    )
    recognition_fallback_top_k: int = field(
        default=5,
        metadata={"help": "Candidates accepted as clues when recognition is disabled."},
    )
    recognition_max_tokens: int = field(
        default=1024, metadata={"help": "Output tokens for one recognition request."}
    )

    # ------------------------------------------------------------------ sparse associative recall and rounds (3.6, 3.7)
    enable_sparse_memory: bool = field(
        default=True,
        metadata={
            "help": "False accesses evidence of recognized engrams directly (ablation)."
        },
    )
    recall_top_engrams: int = field(
        default=30,
        metadata={"help": "Highest-support engrams that supply passages per round."},
    )
    max_recall_rounds: int = field(
        default=2, metadata={"help": "Round limit; 1 is the single-round ablation."}
    )
    clue_max_tokens: int = field(
        default=1024,
        metadata={"help": "Output tokens for one clue-extraction request."},
    )
    fallback_top_k: int = field(
        default=8,
        metadata={
            "help": "Passages taken from ordinary semantic retrieval when sparse recall is unavailable."
        },
    )

    # ------------------------------------------------------------------ evidence and answer generation (3.7)
    evidence_token_budget: int = field(
        default=2400,
        metadata={"help": "One total token allowance for the final evidence set."},
    )
    max_evidence_passages: int = field(
        default=8, metadata={"help": "Upper bound on selected passages."}
    )
    present_in_source_order: bool = field(
        default=False,
        metadata={
            "help": "Present selected passages in ingestion order instead of rank order."
        },
    )
    qa_max_tokens: int = field(
        default=1024, metadata={"help": "Output tokens for answer generation."}
    )
    retrieval_k_list: Tuple[int, ...] = field(
        default=(1, 2, 5, 8), metadata={"help": "k values for Recall@k."}
    )

    def __post_init__(self) -> None:
        self.retrieval_k_list = tuple(self.retrieval_k_list)
        self.validate()

    def validate(self) -> None:
        positive_ints = {
            "encoder_batch_size": self.encoder_batch_size,
            "hashing_encoder_dim": self.hashing_encoder_dim,
            "extraction_max_workers": self.extraction_max_workers,
            "extraction_max_tokens": self.extraction_max_tokens,
            "address_dim": self.address_dim,
            "address_sparsity": self.address_sparsity,
            "num_locations": self.num_locations,
            "target_activations": self.target_activations,
            "candidate_budget": self.candidate_budget,
            "recognition_fallback_top_k": self.recognition_fallback_top_k,
            "recognition_max_tokens": self.recognition_max_tokens,
            "recall_top_engrams": self.recall_top_engrams,
            "max_recall_rounds": self.max_recall_rounds,
            "clue_max_tokens": self.clue_max_tokens,
            "fallback_top_k": self.fallback_top_k,
            "evidence_token_budget": self.evidence_token_budget,
            "max_evidence_passages": self.max_evidence_passages,
            "qa_max_tokens": self.qa_max_tokens,
        }
        for name, value in positive_ints.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if self.address_sparsity >= self.address_dim:
            raise ValueError("address_sparsity must be smaller than address_dim.")
        if self.activation_radius is not None:
            if (
                not isinstance(self.activation_radius, int)
                or not 0 <= self.activation_radius <= 2 * self.address_sparsity
            ):
                raise ValueError(
                    "activation_radius must be an integer in [0, 2 * address_sparsity]."
                )
        if self.priming_weight < 0:
            raise ValueError("priming_weight must be non-negative.")
        if self.cue_preparation not in CUE_PREPARATION_MODES:
            raise ValueError(f"cue_preparation must be one of {CUE_PREPARATION_MODES}.")
        if self.encoder_provider not in ENCODER_PROVIDERS:
            raise ValueError(f"encoder_provider must be one of {ENCODER_PROVIDERS}.")
        if self.encoder_device not in ENCODER_DEVICES:
            raise ValueError(f"encoder_device must be one of {ENCODER_DEVICES}.")
        if self.encoder_precision not in ENCODER_PRECISIONS:
            raise ValueError(f"encoder_precision must be one of {ENCODER_PRECISIONS}.")
        if self.encoder_max_length is not None and self.encoder_max_length < 8:
            raise ValueError("encoder_max_length must be at least 8 when set.")
        if self.llm_token_param not in (None, "max_tokens", "max_completion_tokens"):
            raise ValueError(
                "llm_token_param must be 'max_tokens', 'max_completion_tokens' or None."
            )
        if self.temperature is not None and not 0 <= self.temperature <= 2:
            raise ValueError("temperature must lie in [0, 2].")
        if self.chunk_token_size is not None and self.chunk_token_size < 16:
            raise ValueError("chunk_token_size must be at least 16 when set.")
        if not self.retrieval_k_list or any(k < 1 for k in self.retrieval_k_list):
            raise ValueError("retrieval_k_list must contain positive integers.")

    def to_dict(self) -> dict:
        return asdict(self)
