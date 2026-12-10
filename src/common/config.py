from pathlib import Path
from functools import lru_cache
import yaml
from typing import Literal, Union, Annotated

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.common.path import PROJECT_ROOT


# Настройки из .env
class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra='ignore'
    )

    configs_dir: Path
    evaluation_configs_dir: Path

    input_dir: Path
    model_dir: Path

    output_dir: Path
    log_dir: Path
    manifest_dir: Path


# Конфиг генерации модели
class GenerateConfig(BaseModel):
    seed: int = 42
    use_kv_cache: bool
    do_sample: bool
    max_new_tokens: int  
    temperature: float 
    top_p: float
    top_k: int
    repetition_penalty: float
    frequency_penalty: float
    presence_penalty: float


# Конфиг бенчмарков
# Общие поля для любого бенчмарка
class BaseBenchmark(BaseModel):
    name: str
    kind: str  # "hf" или "local"
    location: str
    subset: str | None = None
    split: str = "test"
    revision: str = "main"
    license: str | None = None
    filters: list[dict] | None = None

# Бенчмарк с выбором вариантов (Multiple Choice)
class MCBenchmark(BaseBenchmark):
    type: Literal["mc"] = "mc"
    question_field: str = "question"
    options_field: str = "options"
    answer_field: str = "answer"

# Бенчмарк со свободным ответом (QA)
class QABenchmark(BaseBenchmark):
    type: Literal["qa"] = "qa"
    question_field: str = "question"
    reference_field: str = "answer"  # эталонный ответ

# Объединяем через дискриминатор
BenchmarkSource = Annotated[
    Union[MCBenchmark, QABenchmark],
    Field(discriminator="type")
]

class LanguageBenchmarks(BaseModel):
    sources: list[BenchmarkSource]

class BenchmarkConfig(BaseModel):
    seed: int
    languages: dict[str, LanguageBenchmarks]


# Конфиг оценки по стадиям
class PTEvalRules(BaseModel):
    perplexity: dict  # {"enabled": true}
    benchmark: dict
    occupancy: dict
    generation_samples: dict

class SFTEvalRules(BaseModel):
    perplexity: dict
    benchmark: dict
    occupancy: dict
    instruction_following: dict
    generation_samples: dict

class AlignmentEvalRules(BaseModel):
    type: str
    perplexity: dict
    benchmark: dict
    occupancy: dict
    preference_accuracy: dict
    generation_samples: dict

class EvaluationRules(BaseModel):
    # Общие поля, которые есть у всех стадий (можно сделать опциональными)
    perplexity: dict | None = None
    benchmark: dict | None = None
    occupancy: dict | None = None
    generation_samples: dict | None = None
    
    # Специфичные для SFT / Alignment (тоже опциональные)
    instruction_following: dict | None = None
    preference_accuracy: dict | None = None
    type: str | None = None  # для alignment (dpo/rlhf)

# Общий конфиг
class Config(BaseModel):
    env: EnvSettings
    generate: GenerateConfig
    benchmarks: BenchmarkConfig
    evaluation: EvaluationRules


# Загрузка yaml по названию
def _load_yaml(env: EnvSettings, filename: str) -> dict:
    path = PROJECT_ROOT / env.configs_dir / filename
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

# Получение настроек из .env
@lru_cache
def get_env_settings() -> EnvSettings:
    return EnvSettings()

# Получение единого конфига
@lru_cache(maxsize=3)
def get_config(stage: str) -> Config:
    env = get_env_settings()
    
    # 1. Генерация
    generate_yaml = _load_yaml(env, "generate_config.yaml")
    generate_config = GenerateConfig(**generate_yaml.get("generate", {}))
    
    # 2. Бенчмарки
    benchmarks_yaml = _load_yaml(env, "benchmarks_config.yaml")
    benchmarks_config = BenchmarkConfig(**benchmarks_yaml.get("benchmark", {}))
    
    # 3. Правила оценки (загружаем файл для конкретной стадии)
    eval_filename = f"{stage}_eval_config.yaml"  # например, pt_eval_config.yaml
    eval_yaml = _load_yaml(env, f"evaluation_configs/{eval_filename}")
    
    # Берем корневой ключ (pt_eval, sft_eval или alignment_eval)
    eval_key = f"{stage}_eval" 
    eval_dict = eval_yaml.get(eval_key, {})
    
    evaluation_rules = EvaluationRules(**eval_dict)
    
    return Config(
        env=env,
        generate=generate_config,
        benchmarks=benchmarks_config,
        evaluation=evaluation_rules,
    )