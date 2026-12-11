# UDPipe Rust 아키텍처 기준선 (`docs/architecture.md`)

이 문서는 UDPipe 1(C++11)과 UDPipe 2(Python 및 TensorFlow)를 순수 안전 Rust 워크스페이스로 재구성할 때 준수해야 하는 계층 경계, 핵심 모듈 계약, 모델 아티팩트 전략, 그리고 검증 거버넌스의 정본 구조를 기술합니다. 활성 아크, 페이즈 진행 상태, 원장 계수, 결정 동결 목록은 정본인 `GEMINI.md`의 프로젝트 상태 절을 기준으로 삼습니다.

---

## 1. 프로젝트 목표 및 아키텍처 핵심 원칙

본 프로젝트는 기존 UDPipe 사용자가 별다른 마찰 없이 Rust 환경으로 전환할 수 있도록 두 가지 최상위 목표를 동시에 추구합니다.

1. **표면 API 및 사용자 경험 연속성 (`DQ-6`)**: 구식 C++ 원시 시그니처나 SWIG 아웃 파라미터 대신 Python Wrapper(`ufal.udpipe`)의 추론·입출력 표면(`Model`, `Pipeline`, `Sentence`, `Word`, `MultiwordToken`, `EmptyNode`, `InputFormat`, `OutputFormat`)과 `udpipe2`의 데이터셋·평가 표면(`Dataset`, `Evaluator`, `Udpipe2Options`)을 1차 기준으로 삼습니다. 다만 Rust 관용구에 맞추어 아웃 파라미터는 `UdpipeResult<T>`(`Result<T, UdpipeError>`)로 치환하고, 메서드명은 `snake_case`로 정렬하며, 공유 추론 자원은 전역 가변 상태를 제거해 `Send + Sync`를 만족하도록 설계합니다.
2. **레거시 분절 해소 및 단방향 파이프라인 정렬 (`DQ-5`)**: UDPipe 1과 UDPipe 2 사이에 얽혀 있던 언어·런타임 이원화와 프로세스 분기 우회를 제거하고, 내부 처리 경로를 `InputFormat -> Tokenizer -> Annotator(AnnotationTasks) -> OutputFormat`의 단방향 파이프라인으로 통합합니다. 태깅, 표제어 추출, 의존 구문 분석이 함께 요청될 때는 작업 마스크(`AnnotationTasks`)를 통해 UDPipe 2의 공유 BiRNN 인코더와 컨텍스트 임베딩을 문장 배치당 1회만 계산하고 활성화된 출력 헤드만 디코딩합니다.
3. **안전성 및 결정론 불변식 (`F-1`)**: 모든 크레이트에 `#![deny(unsafe_code)]`를 기본 적용하며, 프로덕션 경로에서 `.unwrap()`, `.unwrap_or_default()`, `panic!()`, `todo!()`, `unimplemented!()`, 불변식 근거 없는 `.expect()`를 금지합니다. 또한 무작위 해시 시드에 의존하는 비결정적 순회를 배제하여 동일한 입력과 시드에 대해 항상 동일한 결과를 산출합니다.
4. **시점 중립성 및 폐기·구식화 내성 (`F-2`, `DQ-3`, `DQ-14`)**: 워크스페이스 전역에서 `edition = "2024"`, `resolver = "3"`, `license = "MPL-2.0"`, `stable` 도구 체인을 유지합니다. 루트 `Cargo.toml`의 `[workspace.lints]`에서 `unsafe_code`, `deprecated`, `future_incompatible`, `unused_must_use`를 모두 `deny`로 고정하고 전 멤버가 `[lints] workspace = true`로 상속합니다. 외부 크레이트의 타입과 에러는 공개 API 시그니처에 직접 노출하지 않고 내부 래퍼와 `UdpipeError` 뒤로 격리하며, 확장이 열려 있는 공개 열거형과 설정 구조체에는 `#[non_exhaustive]`를 부여합니다. 또한 C FFI 래퍼(`*-sys`) 도입을 배제하고 표준 라이브러리와 순수 안전 Rust 구현을 우선합니다.

---

## 2. 목표 워크스페이스 6계층 단방향 구조

워크스페이스는 순환 의존을 원천 차단하는 6계층 단방향 의존성 그래프로 구성합니다.

```mermaid
flowchart TD
    infra["1계층: udpipe-infra (에러·유니코드·옵션·해시·JSON·바이너리·LZMA1·컨테이너)"]
    core["2계층: udpipe-core (Sentence·CoNLL-U·6종 입출력·AnnotationTasks·평가)"]
    tok["3계층: udpipe-tokenizer (GRU·규칙 토크나이저·다중어 분리기·디토크나이저)"]
    neural["4계층: udpipe-neural (경량 텐서·BiRNN·Biaffine·CLE·WEmbeddingProvider)"]
    train["5계층: udpipe-train (학습 루프·네이티브 번들 오프라인 변환)"]
    apps["6계층: udpipe-cli / udpipe-server (CLI 및 HTTP 서빙)"]
    facade["최상위 파사드: udpipe (공개 API 통합 재노출)"]
    xtask["검증 도구: xtask (5단계 CI 및 원장·금지 패턴 검사)"]

    infra --> core
    core --> tok
    core --> neural
    tok --> neural
    neural --> train
    tok --> apps
    neural --> apps
    train --> apps
    infra --> facade
    core --> facade
    tok --> facade
    neural --> facade
```

### 현재 구축된 워크스페이스 멤버 (5멤버 기준선)

| 멤버 경로 | 크레이트명 | 역할 및 경계 |
|---|---|---|
| `.` | `udpipe` | 최상위 공개 라이브러리 파사드입니다. `udpipe-infra` 기반 타입, `udpipe-core` 전체 공개 표면, 그리고 `udpipe-tokenizer` 전체 공개 표면(`GenericTokenizer`, `CzechTokenizer`, `GruTokenizer`, `GruMatrix`, `GruCellWeights`, `GruTokenizerParams`, `MultiwordSplitter`, `MultiwordExpander`, `TokenizerModel`, `Detokenizer`, `TokenizerOptions`, `new_generic_tokenizer`, `generic_tokenizer`를 지원하는 통합 `new_input_format`)을 루트 및 `pub mod infra`, `pub mod core`, `pub mod tokenizer` 경로로 재노출합니다. |
| `crates/udpipe-infra` | `udpipe-infra` | 1계층 기반 인프라 크레이트입니다. 상위 도메인(문장, 토크나이저, 신경망)에 전혀 의존하지 않으며 8개 모듈로 완결됩니다. |
| `crates/udpipe-core` | `udpipe-core` | 2계층 핵심 도메인·입출력·파이프라인·데이터셋·평가 크레이트입니다. `udpipe-infra`와 내부 격리된 `serde`·`serde_json`만 참조하며 신규 외부 크레이트를 도입하지 않고 7개 모듈로 완결됩니다(`DQ-20`~`DQ-29`). |
| `crates/udpipe-tokenizer` | `udpipe-tokenizer` | 3계층 토큰화·문장 분리·다중어 분리·`.udpipe` 토크나이저 백엔드·디토크나이저 크레이트입니다. `udpipe-core`와 `udpipe-infra`만 참조하며 외부 크레이트 직접 의존 0건을 유지한 채 9개 공개 모듈과 내부 공유 `url_detector`로 완결됩니다(`DQ-30`~`DQ-39`). |
| `xtask` | `xtask` | `publish = false` 검증 도구 크레이트입니다. 순수 Rust 결정 원장 검증기(`check-ledger`)와 5단계 통합 CI(`cargo xtask ci`)를 집행합니다. |

---

## 3. UDPipe 1 · UDPipe 2 통합 경계 및 기각 사항

본 프로젝트는 UDPipe 1과 UDPipe 2의 기능을 그대로 중복 포팅하지 않고 명확한 통합 경계(`DQ-4`~`DQ-8`)를 적용합니다.

- **UDPipe 1에서 선별 흡수하는 영역**: 유니코드 분류·정규화·대소문자 사상(`unilib` 대체), 문장 모델과 6종 입출력 형식(CoNLL-U 등), GRU 및 규칙 토크나이저(`Czech`, `Generic`, `Gru`), 다중어 분리기(`MultiwordSplitter`), 디토크나이저, 그리고 선택적 체코어 PDT-C 형태소 사전 조회(`O-3`)만 순수 Rust로 흡수합니다.
- **UDPipe 2로 일원화하는 영역**: 형태소 태깅(`UPOS`, `XPOS`, `UFeats`), 표제어 추출(`LEMMAS`), 의존 구문 분석(`HEAD`, `DEPREL`)은 모두 UDPipe 2의 공유 BiRNN, 문자·단어·변종 임베딩, Biaffine 어텐션, Chu-Liu-Edmonds(CLE) 최대 신장 트리 디코딩 아키텍처로 일원화합니다. 컨텍스트 임베딩은 `WEmbeddingProvider` 트레이트 아래 `NoneProvider`, `HttpWEmbeddingProvider`, `PrecomputedProvider`의 3종 기본 공급자로 격리합니다(`DQ-7`).

### 기각된 설계안 5종 요약

| 기각 ID | 기각 대상 | 핵심 사유 및 채택 대안 |
|---|---|---|
| `rej:udpipe1-tagger-parser` | UDPipe 1 MorphoDiTa 태거 및 Parsito 전이 파서 포팅 | UDPipe 2 신경망과 구조가 상이해 중복 부채가 과도하므로 UDPipe 2로 일원화하고 `.udpipe`에서는 섹션 1만 추출합니다(`DQ-4`, `DQ-17`). |
| `rej:pickle-serialization` | Rust 런타임 내 Python `pickle` 역직렬화 | Python VM 결합과 보안·결정론 위험 때문에 배제하고 무의존성 네이티브 Rust 번들 포맷과 오프라인 변환 도구를 채택합니다(`DQ-8`, `O-2`). |
| `rej:heavy-ml-frameworks` | `candle`·`burn`·`ort`·`safetensors` 코어 도입 | 소형 순환·선형 구조 대비 의존성과 격리 비용이 과도하므로 경량 자체 텐서·연산 계층을 구축합니다(`DQ-7`). |
| `rej:swig-c-api-surface` | C++ 원시 시그니처 및 SWIG 아웃 파라미터 직역 | 실제 사용자층은 Python 표면을 사용하며 아웃 파라미터는 불변식 `F-1`과 충돌하므로 `UdpipeResult<T>`와 `snake_case`로 정렬합니다(`DQ-6`, `DQ-9`). |
| `rej:external-lzma-crates` | `lzma-rust2`·`xz2`·`lzma-sys` 외부 LZMA 크레이트 도입 | C FFI 빌드 종속성과 외부 유지보수 리스크를 배제하기 위해 순수 안전 Rust raw LZMA1 디코더·인코더를 직접 구현합니다(`DQ-15`). |

---

## 4. `udpipe-infra` 모듈 아키텍처 (완료 기준)

`crates/udpipe-infra`는 아래 8개 모듈로 구성되며, 외부 의존성은 루트 `[workspace.dependencies]`에 승인된 5종(`thiserror`, `serde`, `serde_json`, `unicode-normalization`, `unicode-general-category`)으로 제한됩니다. 5종 크레이트의 어떤 타입이나 에러도 공개 시그니처에 노출되지 않습니다.

| 모듈 | 핵심 공개 항목 | 책임 및 안전·결정론 보장 |
|---|---|---|
| `error` | `UdpipeError` (`#[non_exhaustive]`), `UdpipeResult<T>` | 10종 변형(`Io`, `BinaryCodec`, `Unicode`, `Format`, `InvalidOption`, `Config`, `Model`, `Tensor`, `Unimplemented`, `Internal`)을 제공합니다. `std::io::Error`와 `serde_json::Error`를 내부 `From` 변환으로 격리하며, 미구현 기능은 원장 이연 ID(`deferred_id`)를 실어 명시적으로 반환합니다(`DQ-9`). |
| `unicode` | `GeneralCategory`, `CategoryMask`, `validate_utf8`, 단순 대소문자 변환, NFC/NFD/NFKC/NFKD | 30개 일반 카테고리와 7대 합성 범주, `LUT`, `LC` 마스크를 제공합니다. `unilib`의 1:1 단순 대소문자 사상 테이블과 엄격한 UTF-8 검증(`UdpipeError::Unicode` 반환)을 구현합니다(`DQ-10`, `DQ-13`). |
| `options` | `NamedValues` | 세미콜론(`;`)·등호(`=`) 구분 옵션 문자열을 `BTreeMap`에 결정론적으로 저장합니다. 순수 메모리 파서 `parse`(`file:` 거부)와 파일 읽기를 허용하는 `parse_with_files`를 분리하고, `data:<len>:<bytes>` 검증, 중복 플래그 보존 규칙, 왕복 무손실 `format_canonical`을 제공합니다(`DQ-11`, `DQ-13`). |
| `hash` | `fnv1a_64`, `DeterministicHasher`, `DeterministicBuildHasher`, `DeterministicMap`, `DeterministicSet` | 고정 시드 64비트 FNV-1a 해시와 결정론적 컬렉션 별칭을 제공해 실행 간 해시 및 순회 순서 변동을 차단합니다(`DQ-11`). |
| `json` | `JsonValue`, `Udpipe2Manifest` (`#[non_exhaustive]`), JSON/JSONL 입출력 | `serde_json::Value`를 자체 `JsonValue` 열거형으로 격리합니다. `udpipe2.py`의 `options.json` 핵심 키를 원본 기본값으로 타입화하고, `parse`/`single_root`의 `0`/`1` 정수 호환 직렬화와 `extra: BTreeMap<String, JsonValue>` 무손실 보존을 제공합니다(`DQ-12`, `DQ-13`). |
| `binary` | `BinaryLimits` (`#[non_exhaustive]`), `BinaryDecoder`, `BinaryEncoder` | 원본 `binary_decoder.h`/`binary_encoder.h`와 호환되는 리틀 엔디안 기본형, 길이 접두 문자열(`< 255` 1바이트, `>= 255` `0xFF` + `u32` LE), 원시 슬라이스 및 벡터 판독을 제공합니다. 할당 전 `checked_mul`, `remaining()`, 그리고 `BinaryLimits`(기본 문자열 `64 MiB`, 컬렉션 `256 MiB`)를 검사해 OOM을 차단합니다(`DQ-16`). |
| `lzma` | `LzmaLimits` (`#[non_exhaustive]`), `LzmaProps`, `compute_poor_crc`, `decode_raw_lzma1`, `encode_raw_lzma1`, `decompress_chunk`, `compress_chunk` | 신규 외부 크레이트 0건, `#![deny(unsafe_code)]`로 원본 `compressor_load.cpp`/`compressor_save.cpp`와 비트 수준 호환되는 raw LZMA1(`writeEndMark = 0`) 디코더·인코더 및 UDPipe 청크 프레이밍(`uncompressed_len`, `compressed_len`, `poor_crc`, 5바이트 `props_encoded`)을 구현합니다. 기본 해제 상한 `256 MiB`, 최대 사전 상한 `64 MiB`를 적용하며, `props`의 `dict_size < 4096` 하한 클램핑, 초기 5바이트 헤더(`0x00`), 입력 전량 소비를 검증합니다(`DQ-15`, `DQ-19`). |
| `container` | `UdpipeContainer`, `TokenizerSection`, `CzechTokenizerLanguage`, `MultiwordSplitterSection`, `LegacySectionSummary` | `.udpipe` 최상위 헤더(`"morphodita_parsito"` 매직, 버전 `1..=3`, v2+ `[0x7F, 0x7F]` 센티넬)와 섹션 1(토크나이저 `Czech`/`Generic`/`Gru` 및 다중어 분리기 버전 `1..=2`)을 추출하고, 섹션 1 종료 직후의 레거시 태거·파서 바이트는 가중치를 파싱하지 않은 채 `num_taggers`와 잔여 바이트 수만 기록하고 종결합니다(`DQ-17`, `DQ-19`). |

### 내부 데이터 흐름 (`container` -> `lzma` -> `binary`)

`.udpipe` 바이너리 입력은 `UdpipeContainer::from_bytes_with_limits`에서 `BinaryDecoder`로 최상위 매직·버전·센티넬과 토크나이저 식별자를 판독합니다. `TokenizerSection::Gru`와 `MultiwordSplitterSection`을 만나면 동일한 `BinaryDecoder` 커서 위에서 `lzma::decompress_chunk`를 호출해 `poor_crc`와 5바이트 속성을 검증한 뒤 순수 안전 Rust raw LZMA1 디코더로 압축을 해제합니다. 해제된 원시 페이로드 바이트(`Vec<u8>`)는 후속 `udpipe-tokenizer` 크레이트가 다시 `BinaryDecoder`로 읽어 GRU 가중치와 다중어 규칙 테이블을 구성합니다.

---

## 5. `udpipe-core` 모듈 아키텍처 (`core-1` · `core-2` 구현 완료)

`crates/udpipe-core`는 1계층 `udpipe-infra` 위에 구축되는 2계층 도메인 크레이트입니다. 신규 외부 크레이트를 추가하지 않고 `udpipe-infra`와 내부 격리된 `serde`·`serde_json`만 참조하며, 1차(`core-1`)와 2차(`core-2`) 페이즈를 거쳐 아래 7개 모듈로 완결되었습니다.

| 모듈 | 상태 | 핵심 공개 항목 | 책임 및 안전·결정론 보장 |
|---|---|---|---|
| `sentence` | `core-1` 완료 | `Sentence`, `Word`, `MultiwordToken`, `EmptyNode` (`#[non_exhaustive]`), `TokenMisc`, `ROOT_FORM` | 0번 가상 루트(`words[0]`)와 1-기반 단어 인덱싱 관례를 유지하면서 `Word::head: Option<usize>`, `real_words`/`real_words_mut`, `MultiwordToken::feats`(CoNLL-U v2 `Typo=Yes`), `unlink_all_words`, `is_empty`, 주석 헬퍼(`has_new_doc`/`new_doc`/`has_new_par`/`new_par`/`sent_id`/`text`), 그리고 `TokenMisc`의 6종 공백 이스케이프와 `SpacesAfter` 규칙을 무손실로 구현합니다(`DQ-20`, `DQ-24`). |
| `input_format` | `core-1` 완료 | `InputFormat`, `new_input_format`, `new_conllu_input_format`, `new_horizontal_input_format`, `new_vertical_input_format`, `new_presegmented_tokenizer` | `conllu`(v1/v2), `horizontal`, `vertical` 스트리밍 리더와 사전 분절 토크나이저 래퍼, 그리고 `immediate` 모드용 `split_immediate_blocks`를 제공합니다. CoNLL-U 파서는 열 수·공백 규칙·ID 단조 증가·MWT 범위·`HEAD` 범위를 엄격히 검증해 줄 번호를 포함한 `UdpipeError::Format`을 반환하고, 미지 포맷이나 옵션 키는 `UdpipeError::InvalidOption`으로 거부하며 `generic_tokenizer`는 `UdpipeError::Model`을 반환합니다(`DQ-21`, `DQ-24`). |
| `output_format` | `core-1` 완료 | `OutputFormat`, `new_output_format`, 6종 개별 팩토리(`conllu`, `epe`, `matxin`, `horizontal`, `plaintext`, `vertical`) | 6종 출력 형식을 결정론적으로 직렬화합니다. `epe`는 `serde_json`을 내부 격리해 RFC 8259 표준 이스케이프와 원본 동일 키 순서를 보장하고, `matxin`은 외부 XML 크레이트 없이 순수 안전 Rust로 `<`, `>`, `&`, `"` 4종 엔티티 치환과 비어 있지 않은 문서의 `<corpus>` 닫힘을 보장합니다(`DQ-21`, `DQ-24`). |
| `pipeline` | `core-1` 완료 | `Pipeline`, `AnnotationTasks`, `AnnotatorOptions`, `Tokenizer`, `Annotator`, `ModelBackend`, `NoopModelBackend` | `Send + Sync` 기반의 단방향 파이프라인(`InputFormat -> Tokenizer -> Annotator(AnnotationTasks) -> OutputFormat`)을 오케스트레이션합니다. `Pipeline::new`에서 입출력 포맷·옵션과 백엔드 지원 여부(`supports_tokenizer`, `supports_tasks`)를 조기 검증하며, `process`는 문서 또는 `immediate` 블록 단위 배치로 `annotate_batch`를 정확히 1회 호출합니다(`DQ-5`, `DQ-22`, `DQ-24`, `term:model-backend`). |
| `lemma` | `core-2` 완료 | `generate_lemma_rule`, `apply_lemma_rule` | `udpipe2_dataset.py`와 호환되는 편집 스크립트 기반 표제어 규칙 생성 및 복원 엔진을 순수 안전 Rust로 구현합니다. Rust 표준 Unicode Full Case Mapping과 스칼라 인덱싱, 원본 동률 해소 조건을 보존하며, 손상되거나 범위를 초과하는 편집 스크립트는 `UdpipeError::Format`으로 명시 거부합니다(`DQ-25`, `DQ-29`, `term:lemma-rule`). |
| `dataset` | `core-2` 완료 | `PAD_ID`, `UNK_ID`, `ROOT_ID`, `Vocabulary`, `FactorKind`, `FactorMapping`, `DatasetOptions`, `DatasetMappings`, `EncodedSentence`, `DatasetBatch`, `Dataset` | `udpipe2_dataset.py`의 9종 팩터와 특수 토큰 ID를 단일 정본 `Sentence` 및 CoNLL-U 파서에 연결합니다. `DatasetMappings`는 `pickle` 없이 버전 명시 JSON(`udpipe-dataset-mappings` v1)으로 왕복 직렬화하며, `Dataset::batches`는 `seed == None`일 때 추론용 길이 정렬 버킷을, `seed == Some(seed)`일 때 외부 크레이트 없는 SplitMix64 결정론적 셔플 배치를 생성합니다(`DQ-26`, `DQ-29`, `DQ-14`). |
| `evaluator` | `core-2` 완료 | `EvaluationOptions`, `MetricScore`, `EvaluationReport`, `Evaluator`, `METRIC_NAMES` | `udpipe2_eval.py`와 호환되는 공식 Universal Dependencies 13종 지표(`Tokens`, `Sentences`, `Words`, `UPOS`, `XPOS`, `UFeats`, `AllTags`, `Lemmas`, `UAS`, `LAS`, `CLAS`, `MLAS`, `BLEX`)와 `-v`/`-c` 표 포매터(`format_table`, `format_counts_table`)를 구현합니다. Unicode `Zs` 공백 제거, 다중어 LCS 정렬, 21종 보편 자질, 29종 내용어·7종 기능어 관계 필터링을 적용하며, 원문 불일치·순환 트리·다중 루트 위반을 `UdpipeError::Format`으로 거부합니다(`DQ-27`, `DQ-28`, `DQ-29`). |

---

## 6. `udpipe-tokenizer` 모듈 아키텍처 (`tokenizer-1` · `tokenizer-2` 구현 완료)

`crates/udpipe-tokenizer`는 `udpipe-core`와 `udpipe-infra` 위에 구축되는 3계층 크레이트이며 외부 크레이트를 직접 의존하지 않습니다(`DQ-30`~`DQ-39`). 1차 페이즈(`tokenizer-1`)에서 공통 2계층 래퍼, 공유 URL·이메일 검출기, 규칙 토크나이저 2종, 통합 입력 포맷 팩토리, 통계 디토크나이저를 완결했고, 2차 페이즈(`tokenizer-2`)에서 순수 안전 Rust `f32` 양방향 GRU 신경망 토크나이저, 다중어 분리기, `.udpipe` 섹션 1 직접 적재 백엔드를 추가해 호스트 `g++` 기반 원본 C++ 1:1 출력 패리티 검증까지 마쳤습니다.

| 모듈 | 상태 | 핵심 공개 항목 | 책임 및 안전·결정론 보장 |
|---|---|---|---|
| `raw` | `tokenizer-1` 완료 | `TokenSpan`, `RawTokenizer`, `MultiwordExpander` | 바이트 범위와 유니코드 스칼라 범위를 함께 보관하는 `TokenSpan`, 저수준 문장 단위 토큰 추출 트레이트 `RawTokenizer`, 그리고 `UdpipeResult<()>`로 오류를 전파하는 다중어 분리 훅 `MultiwordExpander`를 정의합니다(`DQ-30`, `DQ-34`, `term:raw-tokenizer`). |
| `wrapper` | `tokenizer-1` 완료 | `TokenizerOptions` (`#[non_exhaustive]`), `TokenizerInputFormat` | `normalized_spaces`, `presegmented`, `ranges` 3종 옵션만 수용해 미지 키(레거시 `joint_with_parsing` 포함)를 `UdpipeError::InvalidOption`으로 거부합니다. 원본 `morphodita_tokenizer_wrapper`와 동일하게 공백 누적, `TokenRange` 누적, 내부 공백 정규화, `MISC` 기록 순서, `# newdoc`/`# newpar`/`# sent_id`/`# text` 생성 및 `new_presegmented_tokenizer` 결합을 수행합니다(`DQ-30`, `DQ-34`). |
| `url_detector` (내부) | `tokenizer-1` 완료 | 내부 공유 모듈 (`tokenize_url_email`) | `ragel_tokenizer::ragel_url_email` 문법과 버전 분기(`0` 비활성, `1` v1 `urlpath`, `>= 2` v2 괄호 균형·유니코드 `u_alnum` `urlpath`)를 순수 안전 Rust로 구현해 `GenericTokenizer`, `CzechTokenizer`, `GruTokenizer`가 공유합니다(`DQ-31`, `DQ-34`). |
| `generic` | `tokenizer-1` 완료 | `GenericTokenizer` (`Send + Sync`, `Tokenizer`) | `udpipe_infra::unicode::CategoryMask` 기반의 순수 안전 Rust 범용 규칙 토크나이저(`version` 1~2, 긴급 문장 분할, 1문자 대문자 이니셜 예외)와 `TokenizerSection::Generic` 생성자를 제공합니다(`DQ-31`, `DQ-34`). |
| `czech` | `tokenizer-1` 완료 | `CzechTokenizer` (`Send + Sync`, `Tokenizer`) | `CzechTokenizerLanguage::{Czech, Slovak}`, 소수점 쉼표(`[.,]`), 체코어 고유 105건·슬로바키아어 고유 101건 소문자 약어 테이블(`to_lowercase_char`), `TokenizerSection::Czech` 생성자를 제공합니다(`merge_hyphenated`는 `O-3` 이연 경계에 따라 비활성, `DQ-31`, `DQ-34`). |
| `factory` | `tokenizer-1` 완료 | `new_generic_tokenizer`, `new_input_format` | `generic_tokenizer` 및 `generic_tokenizer=<opts>`를 `GenericTokenizer` 기반으로 생성하고, 나머지 입력 포맷(`conllu`, `horizontal`, `vertical`)을 `udpipe_core::new_input_format`에 위임합니다. 최상위 `udpipe::new_input_format`으로 승격 재노출됩니다(`DQ-31`, `DQ-33`). |
| `detokenizer` | `tokenizer-1` 완료 | `Detokenizer` (`#[non_exhaustive]`, `Send + Sync`) | 참조 평문의 소문자화·카테고리화 접미사 배열(Suffix Array) 2종과 6단계 백오프 점수로 `SpaceAfter=No`를 복원합니다. 손상되거나 정렬·비중첩 규칙을 위반한 다중어 토큰 범위는 `UdpipeError::Format`으로 거부합니다(`DQ-32`, `DQ-34`). |
| `gru` | `tokenizer-2` 완료 | `GruTokenizer`, `GruMatrix`, `GruCellWeights`, `GruTokenizerParams` (`#[non_exhaustive]`, `Send + Sync`) | 외부 ML 크레이트 없이 `dim ∈ {16, 24, 64}` 양방향 GRU `f32` 추론, NFKD·`U+3001`/`U+3002`·`unknown_chars` 폴백, 공유 `url_detector` 결합, 슬라이딩 윈도우 및 `allow_spaces` 동작을 순수 안전 Rust로 구현합니다. `from_payload`, `from_section`, `from_params`, `to_payload_bytes`를 제공하며 비정상 헤더·스칼라·비유한 부동소수·비유효 카테고리 비트·후행 바이트를 `UdpipeError::BinaryCodec`으로 거부합니다(`DQ-35`, `DQ-38`, `DQ-39`). |
| `multiword` | `tokenizer-2` 완료 | `MultiwordSplitter` (`#[non_exhaustive]`, `Send + Sync`, `MultiwordExpander`) | `MultiwordSplitterSection`(버전 `1..=2`)을 UTF-8 바이트 반전 `BTreeMap` 규칙 테이블(`full_rules`, `suffix_rules`)로 디코딩하고 `to_payload_bytes` 왕복 직렬화를 제공합니다. 스칼라 단위 소문자 바이트 길이 누적으로 유효 UTF-8 접두사를 슬라이스하며, `UPPER_ALL`/`UPPER_FIRST`/`UPPER_OTHER` 대소문자 복원과 `MultiwordToken` `MISC` 배치를 수행합니다(`DQ-36`, `DQ-38`, `DQ-39`). |
| `model` | `tokenizer-2` 완료 | `TokenizerModel` (`#[non_exhaustive]`, `Send + Sync`, `Tokenizer`, `ModelBackend`) | `UdpipeContainer`를 통해 `.udpipe` 섹션 1(`Generic`/`Czech`/`Gru` 및 선택적 `MultiwordSplitter`)을 외부 변환 없이 직접 스트리밍 적재하고 `Pipeline`과 종단간 연결합니다. 토크나이저 미포함 모델(`has_tokenizer == 0`)은 적재를 허용하되 `new_tokenizer` 호출 시 `UdpipeError::Model`을 반환하며, 태깅·파싱 요청에는 `UdpipeError::Model`을 반환하고 `legacy_sections()`로 레거시 스킵 진단을 노출합니다(`DQ-37`, `DQ-38`, `DQ-39`, `term:tokenizer-model`). |

---

## 7. 모델 아티팩트 및 포맷 전략

1. **기존 `.udpipe` 토크나이저 파일 직접 적재 (`DQ-8`, `DQ-17`)**:
   - 사용자가 기존에 보유한 `.udpipe` 모델 파일을 외부 변환 도구 없이 그대로 적재할 수 있도록 `UdpipeContainer`가 최상위 헤더와 섹션 1을 직접 판독합니다.
   - 원본 저장소 실측 결과 `.udpipe` 파일은 섹션 1에 토크나이저(`CZECH=0`, `GENERIC=2`, `GRU=3`; `ENGLISH=1`은 원본에서도 직렬화 미지원)와 다중어 분리기를 먼저 배치하고, 섹션 2(`num_taggers`)와 섹션 3(`has_parser`)을 뒤에 배치합니다. 이 구조 덕분에 레거시 태거·파서 가중치를 전혀 해석하지 않고도 토크나이저 섹션만 안전하게 추출할 수 있습니다.
   - 테스트 및 토크나이저 전용 모델 패키징을 위해 `UdpipeContainer::to_tokenizer_only_bytes`는 섹션 1 뒤에 `num_taggers = 0`, `has_parser = 0`의 2바이트 종결부(`[0x00, 0x00]`)를 기록합니다.
2. **UDPipe 2 네이티브 번들 포맷 (`DQ-8`, `DQ-14`, `O-2`)**:
   - TensorFlow 체크포인트와 `mappings.pickle`을 대체하는 자체 네이티브 번들 포맷은 `neural` 및 `training` 아크에서 확정합니다.
   - `DQ-14`의 자체 포맷 규약에 따라 모든 신규 바이너리·번들·매니페스트 포맷은 고유 매직 바이트와 명시적 포맷 버전 번호를 헤더에 필수로 포함하여, 구버전·신버전 간 비호환 입력을 즉시 식별하고 안전하게 거부할 수 있게 설계합니다.

---

## 8. 거버넌스, 검증 파이프라인 및 이연 현황

### 결정 원장과 5단계 `cargo xtask ci`

- **결정 원장 (`docs/decisions/`)**: 불변식(`invariants.json`), 설계 결정(`decisions.json`), 조건부 이연(`deferred.json`), 기각 설계안(`rejected.json`), 도메인 용어(`glossary.json`)의 5종 JSON 레지스터와 규격 문서 `docs/decisions/SPEC.md`가 설계 정본을 형성합니다.
- **5단계 자동 검증 (`cargo xtask ci`, `DQ-2`)**:
  1. `cargo fmt --all -- --check`: 전역 코드 서식 일관성을 검사합니다.
  2. `cargo clippy --workspace --all-targets -- -D warnings`: 모든 타깃에서 경고를 오류로 차단합니다.
  3. `cargo test --workspace`: 전 멤버 크레이트의 단위·통합·문서 테스트를 실행합니다.
  4. `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: 공개 문서 누락과 깨진 링크를 차단합니다.
  5. `cargo xtask check-ledger`: 원장 5종의 스키마·식별자·번호 연속성, `deferred` 상태와 `close_reason` 상호 정합성, 모든 `.rs` 파일의 `// DD:<ID>` 표지 실존 여부, 프로덕션 소스 내 `unsafe`·금지 패턴(`panic!`, `todo!`, `unimplemented!`, `.unwrap()`, `.unwrap_or_default()`, 근거 없는 `.expect(`) 0건, 그리고 `#[error("...")]` 내 `DD:` 표지 혼입 0건을 검증합니다.

### 조건부 이연 항목 현황

| 이연 ID | 상태 | 대상 영역 및 소비 시점 |
|---|---|---|
| `O-1` | **닫힘 (`소비`)** | `.udpipe` 바이너리 컨테이너 코덱, 순수 안전 Rust raw LZMA1, 모델 버전 헤더 및 레거시 섹션 안전 스킵 구현. `infra-2`에서 `DQ-15`, `DQ-16`, `DQ-17` 구현으로 소비되어 닫혔습니다. |
| `O-2` | 살아 있음 | UDPipe 2 네이티브 번들 포맷 사양 및 오프라인 1회 변환 도구 (`neural` 및 `training` 아크에서 소비 예정). |
| `O-3` | 살아 있음 | 체코어 PDT-C 모델용 선택적 MorphoDiTa 형태소 사전 조회 경계 (`neural` 아크에서 소비 예정). |
| `O-4` | 살아 있음 | 대칭 채널별 INT8 사후 양자화, 고빈도 문자 인코딩 캐시, 3단계 실행 프로파일 (`neural` 기준선 검증 이후 소비 예정). |
| `O-5` | 살아 있음 | 코어 외부의 선택적 로컬 양자화 Transformer `WEmbeddingProvider` 크레이트 확장 (`service` 아크 종결 이후 발화 예정). |
