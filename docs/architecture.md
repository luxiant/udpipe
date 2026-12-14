# UDPipe Rust 아키텍처 기준선 (`docs/architecture.md`)

이 문서는 UDPipe 1(C++11)과 UDPipe 2(Python 및 TensorFlow)를 순수 안전 Rust 워크스페이스로 재구성할 때 준수해야 하는 계층 경계, 핵심 모듈 계약, 모델 아티팩트 전략, 그리고 검증 거버넌스의 정본 구조를 기술합니다. 활성 아크, 페이즈 진행 상태, 원장 계수, 결정 동결 목록은 정본인 `GEMINI.md`의 프로젝트 상태 절을 기준으로 삼습니다.

---

## 1. 프로젝트 목표 및 아키텍처 핵심 원칙

본 프로젝트는 기존 UDPipe 사용자가 별다른 마찰 없이 Rust 환경으로 전환할 수 있도록 두 가지 최상위 목표를 동시에 추구합니다.

1. **표면 API 및 사용자 경험 연속성 (`DQ-6`)**: 구식 C++ 원시 시그니처나 SWIG 아웃 파라미터 대신 Python Wrapper(`ufal.udpipe`)의 추론·입출력 표면(`Model`, `Pipeline`, `Sentence`, `Word`, `MultiwordToken`, `EmptyNode`, `InputFormat`, `OutputFormat`)과 `udpipe2`의 데이터셋·평가 표면(`Dataset`, `Evaluator`, `Udpipe2Options`)을 1차 기준으로 삼습니다. 다만 Rust 관용구에 맞추어 아웃 파라미터는 `UdpipeResult<T>`(`Result<T, UdpipeError>`)로 치환하고, 메서드명은 `snake_case`로 정렬하며, 공유 추론 자원은 전역 가변 상태를 제거해 `Send + Sync`를 만족하도록 설계합니다.
2. **레거시 분절 해소 및 단방향 파이프라인 정렬 (`DQ-5`)**: UDPipe 1과 UDPipe 2 사이에 얽혀 있던 언어·런타임 이원화와 프로세스 분기 우회를 제거하고, 내부 처리 경로를 `InputFormat -> Tokenizer -> Annotator(AnnotationTasks) -> OutputFormat`의 단방향 파이프라인으로 통합합니다. 태깅, 표제어 추출, 의존 구문 분석이 함께 요청될 때는 작업 마스크(`AnnotationTasks`)를 통해 UDPipe 2의 공유 BiRNN 인코더와 컨텍스트 임베딩을 문장 배치당 1회만 계산하고 활성화된 출력 헤드만 디코딩합니다.
3. **안전성 및 결정론 불변식 (`F-1`)**: 모든 크레이트에 `#![deny(unsafe_code)]`를 기본 적용하며, 프로덕션 경로에서 `.unwrap()`, `.unwrap_or_default()`, `panic!()`, `todo!()`, `unimplemented!()`, 불변식 근거 없는 `.expect()`를 금지합니다. 또한 무작위 해시 시드에 의존하는 비결정적 순회를 배제하여 동일한 입력과 시드에 대해 항상 동일한 결과를 산출합니다.
4. **시점 중립성 및 폐기·구식화 내성 (`F-2`, `DQ-3`, `DQ-14`, `DQ-87`, `DQ-92`)**: 워크스페이스 전역에서 `version = "1.0.0"`, `edition = "2024"`, `resolver = "3"`, `license = "MPL-2.0"`, `rust-version = "1.95"`, `repository = "https://github.com/luxiant/udpipe"`, `homepage = "https://github.com/luxiant/udpipe"`, `stable` 도구 체인을 유지합니다. 루트 `Cargo.toml`의 `[workspace.lints]`에서 `rust`(`unsafe_code`, `deprecated`, `future_incompatible`, `unused_must_use`) 및 `rustdoc`(`broken_intra_doc_links`)을 모두 `deny`로 고정하고 전 멤버가 `[lints] workspace = true`로 상속합니다. 외부 크레이트의 타입과 에러는 공개 API 시그니처에 직접 노출하지 않고 내부 래퍼와 `UdpipeError` 뒤로 격리하며, 확장이 열려 있는 공개 열거형과 설정 구조체에는 `#[non_exhaustive]`를 부여합니다. 또한 C FFI 래퍼(`*-sys`) 도입을 배제하고 표준 라이브러리와 순수 안전 Rust 구현을 우선합니다.

---

## 2. 목표 워크스페이스 6계층 단방향 구조

워크스페이스는 순환 의존을 원천 차단하는 6계층 단방향 의존성 그래프로 구성합니다.

```mermaid
flowchart TD
    infra["1계층: udpipe-resf-infra (에러·유니코드·옵션·해시·JSON·바이너리·LZMA1·컨테이너)"]
    core["2계층: udpipe-resf-core (Sentence·CoNLL-U·6종 입출력·AnnotationTasks·평가)"]
    tok["3계층: udpipe-resf-tokenizer (GRU·규칙 토크나이저·다중어 분리기·디토크나이저)"]
    neural["4계층: udpipe-resf-neural (경량 텐서·BiRNN·Biaffine·CLE·WEmbeddingProvider)"]
    train["5계층: udpipe-resf-train (학습 인프라·GRU/MWT 학습·.udpipe 패키징·UDPipe 2 학습/변환)"]
    server["6계층: udpipe-resf-server (크로스 플랫폼 멀티스레드 HTTP/1.1 REST 서버·클라이언트·단독 바이너리)"]
    cli["6계층: udpipe-resf-cli (통합 udpipe-resf CLI, optional train feature)"]
    facade["최상위 파사드: udpipe-resf (공개 API 통합 재노출, optional train feature)"]
    xtask["검증 도구: xtask (이원 feature 10단계 CI 및 원장·이중 격리 검사)"]

    infra --> core
    core --> tok
    core --> neural
    tok --> neural
    neural --> train
    infra --> facade
    core --> facade
    tok --> facade
    neural --> facade
    train -. "feature = train" .-> facade
    facade --> server
    facade --> cli
    server --> cli
```

### 현재 구축된 워크스페이스 멤버 (9멤버 `udpipe-resf` `1.0.0` 기준선, `DQ-85`, `DQ-90`~`DQ-94`)

디렉토리 경로(`crates/udpipe-*`)는 Git 이력 연속성을 위해 그대로 유지하며, 공개 대상 8개 크레이트의 패키지명·라이브러리명·바이너리명을 `udpipe-resf` 네임스페이스(`version = "1.0.0"`, `rust-version = "1.95"`)로 통일하고 내부 의존성 전량에 `version = "1.0.0"`을 병기했습니다(`DQ-85`, `DQ-92`). 공개 대상 8개 크레이트는 고유한 `description`·`keywords`(≤5)·`crates.io` 공식 `categories`(≤5)·`readme = "README.md"` 메타데이터를 갖추고 있으며, 루트에는 MPL-2.0 전문 `LICENSE`·Keep a Changelog 1.1.0 `CHANGELOG.md`·9절 리뉴얼 `README.md`와 `exclude = ["/.cargo", "/.gitignore", "/docs"]`를, 하위 7개 배포 크레이트에는 4단 경량 `README.md`를, 선택적 `train` 피처를 지닌 `udpipe-resf`와 `udpipe-resf-cli`에는 안정 도구 체인 기준 `[package.metadata.docs.rs] features = ["train"]`을 배치했습니다(`DQ-90`, `DQ-91`, `DQ-92`).

| 멤버 경로 (유지) | 패키지명 | 라이브러리 / 바이너리명 | 역할 및 경계 |
|---|---|---|---|
| `.` | `udpipe-resf` | `udpipe_resf` (라이브러리 전용) | 최상위 공개 라이브러리 파사드입니다. 기본 feature(`default = []`)는 `udpipe-resf-train`, `candle-core`, `udpipe-resf-server`, `udpipe-resf-cli`에 일절 의존하지 않으며 `udpipe-resf-infra` 기반 타입(`Udpipe2Manifest`, `JsonValue` 포함), `udpipe-resf-core`(`METRIC_NAMES` 포함), `udpipe-resf-tokenizer`, `udpipe-resf-neural` 공개 표면을 루트 및 `pub mod infra`, `core`, `tokenizer`, `neural`로 재노출합니다. 선택적 `train`, `train-cuda`, `train-metal` feature 활성 시 `#[cfg(feature = "train")] pub mod train`으로 `udpipe-resf-train` 표면을 노출하며, 5단 `docs.rs` 크레이트 루트 문서와 실행·`no_run`·`train` doctest, `[package.metadata.docs.rs] features = ["train"]`, `exclude = ["/.cargo", "/.gitignore", "/docs"]`, 실행 예제(`examples/basic_pipeline.rs`, `examples/train_and_bundle.rs`), 루트 `LICENSE`·`CHANGELOG.md`·9절 `README.md`를 제공합니다(`DQ-56`, `DQ-60`, `DQ-73`, `DQ-82`, `DQ-84`, `DQ-85`, `DQ-90`~`DQ-93`). |
| `crates/udpipe-infra` | `udpipe-resf-infra` | `udpipe_resf_infra` | 1계층 기반 인프라 크레이트입니다. 상위 도메인(문장, 토크나이저, 신경망, 학습)에 전혀 의존하지 않으며 8개 모듈로 완결됩니다. |
| `crates/udpipe-core` | `udpipe-resf-core` | `udpipe_resf_core` | 2계층 핵심 도메인·입출력·파이프라인·데이터셋·평가 크레이트입니다. `udpipe-resf-infra`와 내부 격리된 `serde`·`serde_json`만 참조하며 신규 외부 크레이트를 도입하지 않고 7개 모듈로 완결됩니다(`DQ-20`~`DQ-29`, `DQ-41`·`DQ-45` 릴리스 빌드 수정). |
| `crates/udpipe-tokenizer` | `udpipe-resf-tokenizer` | `udpipe_resf_tokenizer` | 3계층 토큰화·문장 분리·다중어 분리·`.udpipe` 토크나이저 백엔드·디토크나이저 크레이트입니다. `udpipe-resf-core`와 `udpipe-resf-infra`만 참조하며 외부 크레이트 직접 의존 0건을 유지한 채 9개 공개 모듈과 내부 공유 `url_detector`로 완결됩니다(`DQ-30`~`DQ-39`). |
| `crates/udpipe-neural` | `udpipe-resf-neural` | `udpipe_resf_neural` | 4계층 순수 안전 Rust `f32` 신경망 추론 코어·MST 디코더·컨텍스트 임베딩 공급자·사후 형태소 중의성 해소·UDPipe 2 추론 엔진·네이티브 번들 v1·통합 `Model`/`Udpipe2Model` 크레이트입니다. 워크스페이스 내부 크레이트(`udpipe-resf-tokenizer`, `udpipe-resf-core`, `udpipe-resf-infra`)와 내부 격리된 `serde`·`serde_json`만 참조하며 신규 외부 크레이트 0건으로 9개 공개 모듈(`tensor`, `ops`, `rnn`, `mst`, `wembedding`, `morpho`, `network`, `bundle`, `model`)을 완결했습니다(`DQ-40`~`DQ-55`, `DQ-86` 모의 서버 테스트 결정론 안정화, `O-3` 소비 닫힘). |
| `crates/udpipe-train` | `udpipe-resf-train` | `udpipe_resf_train` | 5계층 학습 크레이트입니다. 루트 `[workspace.dependencies]`에 신규 승인된 `candle-core = { version = "0.11", default-features = false }` 단일 외부 크레이트를 내부 래퍼와 `UdpipeError` 뒤로 완전히 격리하고(`F-2`, `DQ-56`), `cuda`·`metal` 패스스루 feature를 제공합니다. 공통 학습 인프라·GRU/MWT 학습·`.udpipe` 패키징 8개 공개 모듈(`device`, `rng`, `optim`, `schedule`, `metrics`, `tokenizer_gru`, `multiword`, `udpipe_pack`), 내부 `udpipe2_graph`와 공개 `consistent_feats`·`udpipe2_trainer`, 정식 번들 패키저 `bundle_pack`, 그리고 순수 안전 Rust 오프라인 1회 변환 모듈 `convert`를 제공합니다(`DQ-56`~`DQ-72`, `DQ-88` 공식 LINDAT 모델 실전 변환 검증, `O-2` 소비 닫힘). |
| `crates/udpipe-server` | `udpipe-resf-server` | `udpipe_resf_server` / bin `udpipe-resf-server` | 6계층 서비스 크레이트(`udpipe-resf-server -> udpipe-resf` 기본 추론 전용 단방향 의존)입니다. 신규 외부 크레이트 0건으로 `std::net`·`std::thread`·내부 격리된 `serde`·`serde_json`만 사용하여 결정론적 멀티스레드 모델 레지스트리(`registry`), 순수 안전 Rust HTTP/1.1 전송 계층(`http`), OS 비종속 유계 스레드풀 REST 서버(`server`), 순수 안전 Rust REST 클라이언트(`client`), 단독 바이너리(`udpipe-resf-server`), 그리고 루프백 실행 예제(`cargo run -p udpipe-resf-server --example rest_server_client`)를 제공합니다(`DQ-73`~`DQ-78`, `DQ-82`, `DQ-85`, `rej:async-http-stack`, `term:model-registry`). |
| `crates/udpipe-cli` | `udpipe-resf-cli` | `udpipe_resf_cli` / bin `udpipe-resf` (`doc = false`) | 6계층 통합 CLI 크레이트(`udpipe-resf-cli [optional train] -> { udpipe-resf, udpipe-resf-server }` 단방향 의존)입니다. 외부 CLI 파서 크레이트 도입 없이(`rej:external-cli-parsers`) 테스트 가능한 라이브러리(`udpipe_resf_cli`)와 `doc = false` 단일 통합 바이너리(`udpipe-resf`)를 구성하며, 기본 feature(`default = []`)에서 `udpipe-resf-train`·`candle-core` 무의존을 유지한 채 `run`, `detokenize`, `evaluate`, `serve`, `client` 5종 기본 명령과 선택적 `train` feature 하위 명령 `train`(tokenizer·udpipe2·full)·`convert`(디렉토리·`.npz`)를 제공합니다(`DQ-79`~`DQ-85`, `DQ-88`). |
| `xtask` | `xtask` | bin `xtask` (`publish = false`) | 비배포 거버넌스 검증 도구 크레이트입니다. 순수 Rust 결정 원장 검증기(`check-ledger`), 기본 `udpipe-resf`(`udpipe-resf-train`, `candle-core`, `udpipe-resf-server`, `udpipe-resf-cli` 각 0건) 및 기본 `udpipe-resf-cli`(`udpipe-resf-train`, `candle-core` 각 0건) 이중 의존성 트리 격리 검증, 그리고 기본/`udpipe-resf/train,udpipe-resf-cli/train` 이원 feature 10단계 통합 CI(`cargo xtask ci`)를 집행합니다(`DQ-2`, `DQ-60`, `DQ-61`, `DQ-77`, `DQ-79`, `DQ-83`, `DQ-85`, `DQ-87`, `DQ-89`). |

---

## 3. UDPipe 1 · UDPipe 2 통합 경계 및 기각 사항

본 프로젝트는 UDPipe 1과 UDPipe 2의 기능을 그대로 중복 포팅하지 않고 명확한 통합 경계(`DQ-4`~`DQ-8`)를 적용합니다.

- **UDPipe 1에서 선별 흡수하는 영역**: 유니코드 분류·정규화·대소문자 사상(`unilib` 대체), 문장 모델과 6종 입출력 형식(CoNLL-U 등), GRU 및 규칙 토크나이저(`Czech`, `Generic`, `Gru`), 다중어 분리기(`MultiwordSplitter`), 디토크나이저, 그리고 선택적 체코어 PDT-C 형태소 사전 사후 중의성 해소 경계(`DQ-47`, `O-3` 소비 닫힘)만 순수 Rust로 흡수합니다.
- **UDPipe 2로 일원화하는 영역**: 형태소 태깅(`UPOS`, `XPOS`, `UFeats`), 표제어 추출(`LEMMAS`), 의존 구문 분석(`HEAD`, `DEPREL`)은 모두 UDPipe 2의 공유 BiRNN, 문자·단어·변종 임베딩, 덧셈 편향 Biaffine 어텐션, Chu-Liu-Edmonds(CLE) 최대 신장 트리 디코딩 아키텍처로 일원화합니다. 추론 코어(`crates/udpipe-neural`)는 순수 안전 Rust `f32` 단일 정본으로 구현하고, 컨텍스트 임베딩은 `WEmbeddingProvider` 트레이트 아래 `NoneProvider`, `PrecomputedProvider`, `HttpWEmbeddingProvider`의 3종 기본 공급자로 격리하며, 자동미분이 필요한 후속 `training` 아크(`crates/udpipe-train`)에서만 최상위 `udpipe` 크레이트의 선택적 `train` feature 뒤로 `candle`을 불변식 `F-2` 내부 격리해 도입합니다(`DQ-40`, 기존 `DQ-7` 대체).

### 기각된 설계안 7종 요약

| 기각 ID | 기각 대상 | 핵심 사유 및 채택 대안 |
|---|---|---|
| `rej:udpipe1-tagger-parser` | UDPipe 1 MorphoDiTa 태거 및 Parsito 전이 파서 포팅 | UDPipe 2 신경망과 구조가 상이해 중복 부채가 과도하므로 UDPipe 2로 일원화하고 `.udpipe`에서는 섹션 1만 추출합니다(`DQ-4`, `DQ-17`). |
| `rej:pickle-serialization` | Rust 런타임 내 Python `pickle` 역직렬화 | `DQ-8`, `DQ-48`, `DQ-68`, `DQ-72` 및 `O-2`(소비 닫힘)에 따라 추론 런타임(`udpipe-neural`, `Model::load`)은 `pickle`을 배제한 무의존성 `UDPipe Native Bundle` v1만 적재하고, `crates/udpipe-train`의 오프라인 1회 변환 모듈(`convert`)이 임의 코드 실행 옵코드를 거부하는 비실행 정적 프로토콜 3·4 데이터 부분집합 파서로 기존 `mappings.pickle`을 네이티브 번들로 1회 변환합니다. |
| `rej:heavy-ml-frameworks` | `candle`·`burn`·`ort`·`safetensors` 등 대형 외부 ML 프레임워크 코어 기본 도입 | 추론 코어(`udpipe-neural`)는 신규 외부 크레이트 0건의 순수 안전 Rust `f32` 텐서·연산 계층을 구축하고 컨텍스트 임베딩은 `WEmbeddingProvider` 뒤로 격리하며, 자동미분이 필요한 후속 `training` 아크(`udpipe-train`)에서만 선택적 `train` feature 뒤로 `candle`을 불변식 `F-2` 내부 격리해 도입합니다(`DQ-40`). |
| `rej:swig-c-api-surface` | C++ 원시 시그니처 및 SWIG 아웃 파라미터 직역 | 실제 사용자층은 Python 표면을 사용하며 아웃 파라미터는 불변식 `F-1`과 충돌하므로 `UdpipeResult<T>`와 `snake_case`로 정렬합니다(`DQ-6`, `DQ-9`). |
| `rej:external-lzma-crates` | `lzma-rust2`·`xz2`·`lzma-sys` 외부 LZMA 크레이트 도입 | C FFI 빌드 종속성과 외부 유지보수 리스크를 배제하기 위해 순수 안전 Rust raw LZMA1 디코더·인코더를 직접 구현합니다(`DQ-15`). |
| `rej:async-http-stack` | `tokio`·`hyper`·`axum`·`reqwest` 등 대형 비동기 런타임 및 외부 HTTP 프레임워크 도입 | CPU 바운드 추론 특성상 비동기 런타임의 이점이 제한적이고 전이 의존성 폭증 및 유지보수 파손 위험이 불변식 `F-2`와 `DQ-14`에 반하므로, 표준 라이브러리 `std::net`과 유계 고정 워커 스레드풀 위에 순수 안전 Rust HTTP/1.1 서버·클라이언트를 직접 구현합니다(`DQ-73`~`DQ-76`). |
| `rej:external-cli-parsers` | `clap`·`argh`·`bpaf`·`structopt` 등 외부 CLI 인자 파서 크레이트 도입 | proc-macro 전이 의존성과 잦은 메이저 버전 변경이 시점 중립성(`F-2`, `DQ-14`)을 저해하므로, `std::env::args` 기반 순수 안전 Rust 파서와 단위·서브프로세스 테스트를 직접 구현합니다(`DQ-76`, `DQ-79`, `DQ-80`, `DQ-81`). |

---

## 4. `udpipe-resf-infra` 모듈 아키텍처 (완료 기준)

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

## 5. `udpipe-resf-core` 모듈 아키텍처 (`core-1` · `core-2` 구현 완료)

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

## 6. `udpipe-resf-tokenizer` 모듈 아키텍처 (`tokenizer-1` · `tokenizer-2` 구현 완료)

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

## 7. `udpipe-resf-neural` 모듈 아키텍처 (`neural-1` · `neural-2` · `neural-3` 공식 종결)

`crates/udpipe-neural`은 `udpipe-tokenizer`, `udpipe-core`, `udpipe-infra` 위에 구축되는 4계층 크레이트이며 신규 외부 크레이트를 추가하지 않고 9개 공개 모듈로 완결해 `neural` 아크를 공식 종결했습니다(`DQ-40`~`DQ-55`). 추론 코어는 외부 머신러닝 프레임워크 없이 순수 안전 Rust(`#![deny(unsafe_code)]`) `f32` 단일 정본으로 완결하며, 자동미분과 역전파가 필요한 후속 `training` 아크(`crates/udpipe-train`)에서만 최상위 `udpipe` 크레이트의 선택적 `train` feature 뒤로 `candle`을 불변식 `F-2` 내부 격리해 도입합니다(`DQ-40`).

| 모듈 | 상태 | 핵심 공개 항목 | 책임 및 안전·결정론 보장 |
|---|---|---|---|
| `tensor` | `neural-1` 완료 | `Tensor`, `TensorView` | 행 우선 연속 `Vec<f32>` 저장소와 임의 랭크 형상을 관리합니다. 형상 곱 오버플로(`checked_mul`), 원소 수 불일치, 인덱스 범위 이탈, 비유한(`NaN`/`Inf`) 값을 패닉 없이 `UdpipeError::Tensor`로 거부합니다(`DQ-40`, `DQ-41`, `F-1`). |
| `ops` | `neural-1` 완료 | `matmul_2d`, `matmul_2d_transpose_rhs`, `linear`, `add_bias`, `embedding_lookup`, `embedding_lookup_nd`, `add`, `mul`, `concat_last_dim`, `tanh`, `sigmoid`, `relu`, `leaky_relu`, `softmax_last_dim`, `log_softmax_last_dim`, `argmax_last_dim`, `BiaffineArcWeights`, `biaffine_arc`, `BiaffineLabelWeights`, `biaffine_label` | 캐시 친화적이고 결정론적인 행렬·선형·임베딩·활성화·수치 안정적 소프트맥스 연산과 `udpipe2.py` 실측 정본인 덧셈 편향 Biaffine($(d + b_d)^{\top} W (h + b_h)$) 커널을 제공합니다(`DQ-40`, `DQ-41`, `DQ-45`). |
| `rnn` | `neural-1` 완료 | `DEFAULT_LSTM_FORGET_BIAS`, `BiRnnMerge`, `LstmWeights`, `GruWeights`, `RnnOutput`, `BiRnnOutput`, `lstm_step`, `gru_step`, `lstm_forward`, `gru_forward`, `bi_lstm`, `bi_gru` | `udpipe2.py`의 TensorFlow `compat.v1` `LSTMCell` (`(i, j, f, o)` 순서, `forget_bias = 1.0`, `tanh`), `GRUCell` (`(r, u)` 순서, `reset_after = false`), 양방향 `Concat`/`Sum` 결합 및 `sequence_length` 초과 패딩 타임스텝 `0.0` 마스킹을 1:1 구현합니다(`DQ-40`, `DQ-41`, `DQ-45`). |
| `mst` | `neural-1` 완료 | `RootConstraint` (`MultiRoot`, `ExactSingleRoot`, `Udpipe2SingleRoot`), `MstOptions`, `MstResult`, `chu_liu_edmonds`, `chu_liu_edmonds_with_options` | `scores[dep, head]` 정방 행렬(인덱스 0 가상 루트, 대각선 제외, 내부 `f64` 누적, 오름차순 `head` 스캔 + 엄격 초과 `>` 동률 해소) 기반 Chu-Liu-Edmonds 최대 신장 트리 디코더를 구현합니다. 작은 그래프 브루트포스 오라클과 원본 C++ `chu_liu_edmonds_internal.cpp` 1:1 교차 검증을 통과했습니다(`DQ-42`, `DQ-45`). |
| `wembedding` | `neural-1` 완료 | `WEmbeddingBatch`, `WEmbeddingProvider`, `NoneProvider`, `PrecomputedProvider`, `HttpWEmbeddingConfig`, `HttpWEmbeddingProvider` | `Send + Sync` 컨텍스트 임베딩 트레이트와 3종 기본 공급자를 제공합니다. `PrecomputedProvider`는 EOCD -> Central Directory 순수 Rust `ZIP_STORED` `.npz` 판독기(`arr_<index>` 및 `arr_<index>.npy`, `<f2` IEEE 754 반정밀도 디코딩 및 `<f4`, 다중 파일 `axis=1` 결합)를 구현하고, `HttpWEmbeddingProvider`는 `std::net::TcpStream` 기반 최소 HTTP/1.1 클라이언트(`POST /wembeddings`, `GET /status`, `Content-Length`·EOF·`chunked` 수용, 미지원 스킴·압축 거부)를 제공합니다(`DQ-40`, `DQ-43`, `DQ-45`, `term:wembedding-provider`). |
| `morpho` | `neural-2` 완료 | `MorphoAnalysis`, `MorphoDisambiguation`, `MorphoDictionary`, `InMemoryMorphoDictionary`, `czech_lemma_id`, `disambiguate_token`, `disambiguate_sentence` | 체코어 PDT-C 선택적 `morphodita` 사후 중의성 해소 경계를 레거시 C++ `.dict` 오토마타 포팅 없이 순수 안전 Rust `Send + Sync` 트레이트와 결정론적 `BTreeMap`·버전 명시 JSON 사전(`udpipe-morpho-dictionary` v1)으로 완결합니다. `udpipe2.py:403-454`의 분석 0건·1건·다중건 분기와 `+ 0.5` 마진, 그리고 `czech_lemma_addinfo::lemma_id_len` 절단 규칙을 1:1 구현해 `O-3`을 소비 닫힘으로 처분했습니다(`DQ-47`, `DQ-50`, `O-3`, `term:morpho-dictionary`). |
| `network` | `neural-2` 완료 | `DenseWeights`, `RnnLayerWeights`, `TagHeadWeights`, `ParserTagEmbeddings`, `ParserWeights`, `ConsistentFeatsTable`, `Udpipe2Weights`, `Udpipe2Network`, `PredictOptions`, `SentencePrediction`, `BatchPrediction` | `udpipe2.py`의 다중 태스크 공유 BiRNN 추론 그래프를 순수 안전 Rust `f32`로 구현합니다. 배치당 1회 공유 인코더 실행(`DQ-5`), WE/CLE 조건부 합산·연결, 다중 변종, 컨텍스트 임베딩, `rnn_layers == 0` 128차원 예측 태그 임베딩 파서, `consistent_feats` 마스킹, `LEMMAS` 원형 폴백, `MorphoDictionary` 사후 해소, 그리고 `AnnotationTasks` 선택 디코딩을 지원하며 호스트 `numpy 2.4.4` 레퍼런스 교차 검증(`max abs diff < 1e-5`)을 통과했습니다(`DQ-46`, `DQ-49`, `DQ-50`). |
| `bundle` | `neural-2` 완료 | `BUNDLE_MAGIC`, `BUNDLE_FORMAT_VERSION`, `BundleLimits`, `Udpipe2Bundle` | `pickle`과 TensorFlow 체크포인트를 대체하는 무의존성 `UDPipe Native Bundle` v1 아카이브의 결정론적 직렬화·역직렬화를 구현합니다. 24바이트 고정 헤더(`b"UDPIPE2\0"`, 버전 `1`, 예약 플래그 `0`, 페이로드 전체 64비트 FNV-1a 체크섬)와 5개 페이로드 섹션, 사전순 정렬 정규 `f32` 텐서 디렉토리를 검증하며 변조·비정렬·중복·미지·누락·비유한·OOM 상한 초과·후행 바이트를 거부합니다(`DQ-48`, `DQ-50`, `term:udpipe-bundle`). |
| `model` | `neural-3` 완료 | `Model`, `ModelLimits`, `Udpipe2Model` (`#[non_exhaustive]`, `Send + Sync`, `Tokenizer`, `Annotator`, `ModelBackend`) | `Udpipe2Bundle`·`Udpipe2Network`·내장 또는 외부 `.udpipe` `TokenizerModel`·`WEmbeddingProvider`(기본 `NoneProvider`)·선택적 `MorphoDictionary`·`PredictOptions`를 `Udpipe2Model`로 통합합니다. 최상위 `Model`은 `b"UDPIPE2\0"` 번들과 `b"\x12morphodita_parsito"` `.udpipe` 컨테이너를 매직 바이트로 자동 판별하고 `ModelLimits`(`bundle`, `binary`, `lzma`)를 내장 토크나이저까지 전파하며, `ufal.udpipe` 정적 상수 4종(`DEFAULT`, `TOKENIZER_NORMALIZED_SPACES`, `TOKENIZER_PRESEGMENTED`, `TOKENIZER_RANGES`)과 `tag`/`parse`/`annotate`/`new_tokenizer` 표면을 제공합니다. `annotate_batch`는 배치당 1회 공유 인코더 실행(`DQ-5`)과 빈 `tagger`·`parser` 옵션 엄격 검증(`UdpipeError::InvalidOption`)을 집행합니다(`DQ-51`, `DQ-52`, `DQ-53`, `DQ-54`, `DQ-55`). |

---

## 8. `udpipe-resf-train` 모듈 아키텍처 (`training-1` · `training-2` · `training-3` 공식 종결)

`crates/udpipe-train`은 5계층 학습 크레이트(`udpipe [features = ["train"]] -> udpipe-train -> udpipe-neural -> udpipe-tokenizer -> udpipe-core -> udpipe-infra`)이며 `DQ-56`~`DQ-72` 구현으로 `training` 아크를 공식 종결했습니다. 루트 `[workspace.dependencies]`의 기존 5종 외부 크레이트 외에 자동미분용 단일 외부 크레이트 **`candle-core = { version = "0.11", default-features = false }`**(실측 해결 버전 `0.11.1`, `candle-nn` 미도입)만 신규 승인하여 내부 래퍼와 `UdpipeError` 뒤로 완전히 격리합니다(`F-2`, `DQ-56`, `DQ-61`). 로컬 `../udpipe-original/burn/` 및 `cubecl/`은 Cargo 의존성으로 편입하지 않고 설계·알고리즘 참고 저장소로만 활용했습니다(`DQ-57`).

| 모듈 | 상태 | 핵심 공개 항목 | 책임 및 안전·결정론 보장 |
|---|---|---|---|
| `device` | `training-1` 완료 | `TrainDevice` (`#[non_exhaustive]`: `Cpu`, `Cuda(usize)`, `Metal(usize)`, `Auto`) | `Auto`는 CUDA -> Metal -> CPU 순으로 탐색하고, 명시적 `Cuda(id)`·`Metal(id)` 요청이 feature 미활성 또는 장치 부재로 실패하면 무음 폴백 없이 `UdpipeError::Config`로 거부합니다. 내부에 `candle_core::Error -> UdpipeError::Tensor` 변환과 `candle-core` 단독 exact autograd `sigmoid`·`log_softmax`를 격리합니다(`DQ-56`, `DQ-57`, `DQ-61`). |
| `rng` | `training-1` 완료 | `DEFAULT_SEED`, `TrainRng` | 외부 난수 크레이트 없는 순수 안전 Rust SplitMix64 PRNG와 결정론적 Fisher-Yates 셔플, 상수·균등·Glorot uniform/normal·inverted dropout 마스크 생성기를 제공합니다(`DQ-57`, `F-1`). |
| `optim` | `training-1` 완료 | `AdamConfig`, `GradClip` (`#[non_exhaustive]`: `None`, `GlobalNorm(f32)`, `Value(f32)`) | `candle_core::Var` 및 `GradStore` 위에서 동작하는 통합 `Adam`/`AdamW`/`LazyAdam` 옵티마이저를 제공합니다. 기울기 비유한성 검사(`UdpipeError::Tensor` 거부), `burn` 참고 피크 정규화 오버플로 방지 글로벌 L2 노름 클리핑, 그리고 2D 임베딩 행 단위 LazyAdam 선택 갱신을 지원합니다(`DQ-57`). |
| `schedule` | `training-1` 완료 | `LrSchedule` (`#[non_exhaustive]`: `Constant`, `StepDecay`, `PiecewiseConstant`, `LinearDecay`, `CosineDecay`, `ExponentialDecay`) | `f64` 정밀도 학습률 계산과 UDPipe 2 `--epochs` 구간 문법(`"40:1e-3,20:1e-4"`) 파서 `parse_piecewise`, 그리고 단일 에포크 0 나눗셈 방어를 제공합니다(`DQ-57`, `DQ-61`). |
| `metrics` | `training-1` 완료 | `EpochReport`, `EarlyStoppingConfig` (`#[non_exhaustive]`), `TrainObserver`, `NoopObserver` | 에포크별 손실·학습률·검증 점수 보고, `patience`·`min_delta` 기반 higher-is-better 조기 종료 추적기, 그리고 무오버헤드 관찰자 트레이트를 제공합니다(`DQ-57`). |
| `tokenizer_gru` | `training-1` 완료 | `GruTokenizerTrainer`, `GruTokenizerTrainerConfig`, `GruTokenizerTrainOutput` | CoNLL-U 문장에서 원문·3클래스 레이블(`NO_SPLIT`/`END_OF_TOKEN`/`END_OF_SENTENCE`), 전체 문자 어휘·카테고리별 최빈 `unknown_chars`, 슬라이딩 윈도우를 구축하고 `candle-core` 양방향 GRU BPTT로 학습합니다. 학습 결과는 `GruTokenizerParams` 정본 레이아웃(미사용 `H*.b`·`projection_bwd.b` 고정 초기값 보존)으로 추출하며, 순수 `f32` 로짓 패리티(`< 1e-5`)·종단간 토큰화 일치·수렴·동일 시드 바이트 결정론을 검증합니다(`DQ-58`, `DQ-61`). |
| `multiword` | `training-1` 완료 | `MultiwordSplitterTrainer`, `MultiwordSplitterTrainerConfig` | 원본 `multiword_splitter_trainer.cpp`의 4단계 추출·부정 가지치기를 결정론적 `BTreeMap`으로 구현하되, 3단계 `suffix_rules` 추출에서 실제 공통 UTF-8 접두사(`key[..p] == words[0][..p]`, 양쪽 문자 경계, `0 < p < key.len()`)로 한정해 원본 C++의 빈 접미사·중간 UTF-8 절단 결함을 방어하고 `MultiwordSplitter::new`로 생성합니다(`DQ-59`, `DQ-61`). |
| `udpipe_pack` | `training-1` 완료 | `TokenizerPackInput` (`#[non_exhaustive]`), `pack_tokenizer_udpipe_bytes`, `pack_tokenizer_udpipe_file` | 학습된 `GruTokenizer`(또는 `GenericTokenizer`·`CzechTokenizer`)와 선택적 `MultiwordSplitter`를 `UdpipeContainer::new_tokenizer_only`/`to_tokenizer_only_bytes`로 `.udpipe` v3 컨테이너(`num_taggers = 0`, `has_parser = 0`)에 패키징해 `TokenizerModel`·`Model`·`Pipeline` 왕복 실행을 보장합니다(`DQ-59`). |
| `udpipe2_graph` (내부) | `training-2` 완료 | 내부 `Udpipe2Graph`, `ForwardOutputs`, `ForwardTrainOptions`, `pack_batch_contextual_embeddings` | `candle-core` 저수준 연산만으로 `crates/udpipe-neural/src/network.rs` 정본 수식을 1:1 재현합니다. TF 1.x 기본 결정론적 초기화(GRU `gates_bias = 1.0`, Biaffine 6종 `0.0`), `rnn_layers == 0` 예측 태그 임베딩 자연 stop-gradient, `SUM_BY_NONZERO_WEIGHTS` 다중 태스크 손실과 `label_smoothing`, `head < 0` 마스킹 및 `head > len` 거부, 2계층 드롭아웃(내부 10개 지점 및 특수 토큰 보존 `word_dropout`/`char_dropout`), 그리고 `Udpipe2Weights` 양방향 변환과 3종 아키텍처 로짓 패리티(`< 1e-5`)를 제공합니다(`DQ-62`, `DQ-63`, `DQ-67`). |
| `consistent_feats` | `training-2` 완료 | `ConsistentFeatsMode` (`#[non_exhaustive]`: `None`, `FromCorpus`, `FromValrulesJson`), `consistent_feats_from_valrules_json`, `consistent_feats_from_sentences` | `udpipe_infra::json::JsonValue`만으로 UD `valrules/feats.json`을 파싱해 `scripts/gen_consistent_feats_tables.py`와 1:1 일치하는 `[num_upos, num_feats]` 호환 행렬을 생성하고, 외부 규칙 파일이 없는 환경에서는 학습 코퍼스 `(UPOS, FEATS)` 공출현 행렬을 생성합니다. 특수 토큰 4종(`"<pad>"`, `"<unk>"`, `"<root>"`, `"_"`)은 전 UPOS 허용으로 유지하며 손상 JSON·누락 언어·비정상 `FEATS`를 명시 거부합니다(`DQ-65`, `DQ-66`, `DQ-67`). |
| `udpipe2_trainer` | `training-2` 완료 | `Udpipe2Trainer`, `Udpipe2TrainerConfig` (`#[non_exhaustive]`), `Udpipe2TrainOutput` (`#[non_exhaustive]`), `DevMetric` (`#[non_exhaustive]`) | `WEmbeddingProvider`를 학습·개발 코퍼스당 1회만 호출해 문장 인덱스별로 캐싱하고(`PrecomputedProvider` 개발 평가 재주입), `LazyAdam`(임베딩 테이블 한정 희소 갱신)·`GradClip::GlobalNorm`·`LrSchedule::parse_piecewise`·`min_epoch_batches` 반복 규칙으로 학습합니다. 매 에포크 `Udpipe2Network` 추론과 `Evaluator::evaluate_sentences_with_options`로 `EarlyStopper` 및 최고 가중치 보존을 수행하며, 출력 `Udpipe2TrainOutput::to_bundle`으로 `UDPipe Native Bundle` v1을 즉시 생성합니다(`DQ-64`, `DQ-66`, `DQ-67`). |
| `bundle_pack` | `training-3` 완료 | `TokenizerTrainPlan` (`#[non_exhaustive]`), `FullTrainConfig` (`#[non_exhaustive]`), `FullTrainOutput` (`#[non_exhaustive]`), `BundlePackager` (`#[non_exhaustive]`), `train_and_package_bundle` | `training-1`의 GRU 토크나이저·다중어 분리기 학습 및 `.udpipe` v3 패키징과 `training-2`의 UDPipe 2 다중 태스크 학습 및 `consistent_feats` 생성을 하나의 선언적 파이프라인으로 통합합니다. 내장 `.udpipe` 검증, `consistent_feats` 차원 검증, `Udpipe2Bundle::new` + `bundle.to_network()` + `Model::from_bytes_with_limits` 재적재 검증 후 바이트 또는 파일로 출력합니다(`DQ-69`, `DQ-71`, `DQ-72`, `O-2`). |
| `convert` | `training-3` 완료 | `ConvertLimits`, `ConvertOptions`, `ConvertReport` (`#[non_exhaustive]`), `convert_udpipe2_dir_to_bundle`, `convert_udpipe2_dir_to_file`, `convert_udpipe2_npz_to_bundle`, `parse_mappings_pickle_bytes`, `load_tf_v2_checkpoint`, `load_consistent_feats_gzip_npy` | 신규 외부 크레이트 0건의 순수 안전 Rust(`#![deny(unsafe_code)]`)로 기존 UDPipe 2 배포물을 `UDPipe Native Bundle` v1으로 1회 변환해 이연 항목 `O-2`를 최종 소비했습니다. 비실행 정적 프로토콜 3·4 `mappings.pickle` 화이트리스트 파서, RFC 1952 gzip + RFC 1951 DEFLATE + `.npy` 2D `|b1` 리더, `ZIP_STORED`/`ZIP_DEFLATED` `<f4`/`<f2` `.npz` 변환기, 그리고 LevelDB SSTable(비압축·Snappy·masked CRC32C)·최소 protobuf `BundleHeaderProto`/`BundleEntryProto`(다중 샤드 및 분할 슬라이스 재조립)·정본 TF 변수명 매핑 기반 TensorFlow BundleV2 체크포인트 리더를 포함합니다(`DQ-68`, `DQ-70`, `DQ-71`, `DQ-72`, `O-2`, `rej:pickle-serialization`). |

---

## 9. `udpipe-resf-server` 모듈 아키텍처 (`service-1` 공식 종결)

`crates/udpipe-server`는 최상위 기본 추론 `udpipe-resf` 크레이트(`default = []`)만 단방향으로 참조하는 6계층 서비스 크레이트입니다(`DQ-73`, `DQ-85`). 루트 `[workspace.dependencies]`에 신규 외부 크레이트를 0건으로 유지하고 기존 승인 `serde`·`serde_json`만 불변식 `F-2` 내부 격리 원칙으로 사용하여, 크로스 플랫폼 멀티스레드 HTTP/1.1 REST 서버·클라이언트 라이브러리(`udpipe_resf_server`)와 얇은 단독 `udpipe-resf-server` 바이너리를 제공합니다(`DQ-73`~`DQ-78`, `DQ-85`, `rej:async-http-stack`, `term:model-registry`).

| 모듈 | 상태 | 핵심 공개 항목 | 책임 및 안전·결정론 보장 |
|---|---|---|---|
| `registry` | `service-1` 완료 | `ModelCapabilities`, `ModelSource`, `ModelSpec`, `ModelInfo`, `ModelEntry`, `ModelRegistry`, `ModelRegistryBuilder` (`#[non_exhaustive]`, `Send + Sync`) | `BTreeMap` 기반의 불변 모델 레지스트리를 `Arc`로 공유합니다. 빈 레지스트리, 빈 정규 ID·별칭, 상호 중복·충돌, 미존재 `default_model`은 기동 전 `UdpipeError::Config`로 거부합니다. 하이픈(`-`) 구분 자동 접두사는 명시적 ID·별칭과 겹치지 않는 키에 한해 등록 순서 선착순으로 매핑하며, `resolve(None \| Some(""))`는 해석된 정규 기본 모델로 연결하고 실제 모델 지원 능력(`tokenizer`, `tagger`, `parser`)만 순서대로 노출합니다(`DQ-74`, `DQ-78`, `term:model-registry`). |
| `http` | `service-1` 완료 | `HttpMethod`, `HttpStatus`, `HttpLimits`, `HttpHeaders`, `HttpRequest`, `HttpResponse`, `parse_http_request_bytes`, `DEFAULT_MAX_HEADER_BYTES`, `DEFAULT_MAX_BODY_BYTES` | `GET`, `POST`, `OPTIONS`, `HEAD` 요청 라인·헤더 파서와 `Content-Length`·`Transfer-Encoding: chunked` 본문 리더, 쿼리 스트링·`application/x-www-form-urlencoded`·`multipart/form-data`(따옴표 `boundary` 포함) 파라미터 디코더 및 HTTP/1.1 응답 라이터를 순수 안전 Rust로 구현합니다. 헤더·본문 상한 초과(`413`), 비-`identity` `Content-Encoding`·본문 있는 미지원 POST `Content-Type`·`7bit`/`8bit`/`binary` 외 multipart `Content-Transfer-Encoding`(`415`), 문법·UTF-8·손상 form/multipart(`400`)를 명시 거부하며 `POST` 시 동일 키는 본문이 쿼리보다 우선합니다(`DQ-75`, `DQ-78`). |
| `server` | `service-1` 완료 | `ServerLimits`, `ServerConfig`, `UdpipeServer`, `ServerHandle`, `DEFAULT_ACKNOWLEDGEMENTS_URL`, `DEFAULT_WORKER_THREADS`, `DEFAULT_MAX_QUEUED_CONNECTIONS`, `DEFAULT_MAX_SENTENCE_WORDS`, `DEFAULT_TIMEOUT_MS` | Linux 전용 `SO_REUSEPORT` 의존성을 배제한 OS 비종속 `std::net::TcpListener`(포트 `0` 동적 바인딩 지원)와 고정 워커 스레드풀(`worker_threads == 0` 거부), 유계 대기열(포화 시 수락 스레드 비블로킹 즉시 `503` 응답), 읽기·쓰기 타임아웃, 결정론적 워커 `join` 종료(`ServerHandle::shutdown`)를 제공합니다. `GET /models`(실제 능력만 포함, `acknowledgements` 미포함, 해석된 정규 `default_model`)와 `GET\|POST /process`(입력 NFC 정규화, `max_sentence_words` 상한 검증, `X-Billing-Input-NFC-Len` 헤더, `tokenizer` 우선·`input=generic_tokenizer` 지원·`model.annotate_batch` 1회 호출[`DQ-5`], `output=conllu` 시 `# generator` 헤더 미삽입으로 `Pipeline::process` 바이트 패리티 유지, 기본 URL 포함 `acknowledgements`), `/weblicht/*` `404`, `Allow` 포함 `405`, `OPTIONS` `204` CORS preflight, `HEAD` `Content-Length` 유지·본문 생략을 구현합니다(`DQ-74`, `DQ-75`, `DQ-78`). |
| `client` | `service-1` 완료 | `RequestEncoding` (`MultipartFormData` [기본], `FormUrlEncoded`, `QueryGet`), `ClientConfig`, `ProcessRequest`, `ProcessResponse`, `ModelDescription`, `ModelsResponse`, `UdpipeClient`, `DEFAULT_CLIENT_TIMEOUT_MS`, `DEFAULT_MAX_RESPONSE_BYTES` | `std::net::TcpStream` 기반 `http://` 전용 클라이언트(미지원 스킴 `UdpipeError::InvalidOption` 거부)입니다. 타임아웃, `max_response_bytes`(기본 `256 MiB`), `Content-Length`·`chunked`·EOF 응답 수용, 비-`identity` `Content-Encoding` 거부(`UdpipeError::Format`), 결정론적 충돌 회피 multipart boundary, 그리고 `InputFormat::split_immediate_blocks` 경계로 탐욕 병합하되 단일 초과 블록을 절단하지 않고 1청크로 전송하는 `process_batched`(`max_chunk_bytes == 0` 거부)를 제공합니다(`DQ-76`, `DQ-78`). |
| `main` (단독 바이너리) | `service-1` 완료 · `release-1` 개명 | `udpipe-resf-server` 실행 파일 및 순수 Rust 명시적 플래그 인자 파서 | 신규 외부 크레이트 0건의 명시적 플래그 단일 정본(`--bind`, `--threads`, `--default-model`, `--model <ids>=<path>[|<ack>]` 반복, `--max-body-bytes`, `--max-header-bytes`, `--max-queued`, `--max-sentence-words`, `--timeout-ms`, `--wembedding-server`, `-h`/`--help`, `-V`/`--version`)을 파싱하며 원본 위치 인자 튜플은 명확한 사용법 오류로 거부합니다(`DQ-76`, `DQ-78`, `DQ-85`). |

---

## 10. `udpipe-resf-cli` 모듈 아키텍처, 최종 파사드·예제 및 `README.md` (`service-2` 완료 · `release-1` 개명)

`crates/udpipe-cli`는 `udpipe-resf`와 `udpipe-resf-server`만 단방향으로 참조하고 신규 외부 크레이트를 0건으로 유지하는 6계층 통합 CLI 크레이트입니다(`DQ-79`~`DQ-85`, `rej:external-cli-parsers`). `cargo doc` 출력 디렉토리 충돌을 막기 위해 라이브러리 타깃 `[lib] name = "udpipe_resf_cli"`와 `[[bin]] name = "udpipe-resf" (doc = false)`를 분리하고, 기본 feature(`default = []`)에서는 순수 추론 전용을 유지하면서 `train`/`train-cuda`/`train-metal` 패스스루로 학습·오프라인 변환 명령을 노출합니다. 실행 예제는 `cargo run --example basic_pipeline`, `cargo run --example train_and_bundle --features train`, `cargo run -p udpipe-resf-server --example rest_server_client`로 실행합니다.

| 모듈 / 산출물 | 상태 | 핵심 공개 항목 | 책임 및 안전·결정론 보장 |
|---|---|---|---|
| `args` | `service-2` 완료 | `CliError`, `CliResult`, `ParsedAction`, `ArgCursor`, `ArgItem`, `EXIT_SUCCESS`/`EXIT_RUNTIME_ERROR`/`EXIT_USAGE_ERROR` | `--key=val`, `--key val`, `-h`/`--help`, `-V`/`--version`, `--` 종결자를 파싱하고, 알 수 없는 명령·플래그·누락 값·비유효 수치를 종료 코드 `2`, 실행·I/O·모델 오류를 종료 코드 `1`로 일관 매핑합니다(`DQ-79`, `DQ-80`, `rej:external-cli-parsers`). |
| `io_util` | `service-2` 완료 | `InputSource`, `extract_file_stem`, `expand_outfile_template`, `resolve_inputs`, `process_with_outfile` | 입력 파일 디렉토리(`/`, `\`)와 마지막 확장자를 제거하되 `.hidden` 선두 점 파일은 `Path::file_stem` 규약으로 보존하여 템플릿의 모든 `{}`를 치환합니다. `run`·`detokenize`·`client` 전역에서 stdin(미지정) 및 명시적 `"-"` 입력과 `--outfile` 내 `{}` 조합을 종료 코드 `2`로 거부합니다(`DQ-80`, `DQ-84`). |
| `cmd_run` | `service-2` 완료 | `RunOptions`, `parse_run_args`, `execute_run` | `Model::load`와 `Pipeline` 추론을 연결합니다. 단계 미지정 시 `--input`(기본 `conllu`) -> `--output`(기본 `conllu`) 패스스루, `--tokenize`/`--tokenizer`의 `--input` 우선, `input=generic_tokenizer`의 `udpipe::new_input_format -> model.annotate_batch(1회, DQ-5) -> new_output_format`(`--immediate` 포함), `--wembedding-server`/`--wembedding-npz` 상호 배타 거부(코드 `2`), `TokenizerOnly` 모델에 UDPipe 2 옵션 거부(`UdpipeError::Config`, 코드 `1`)를 집행합니다(`DQ-80`, `DQ-84`). |
| `cmd_detokenize` · `cmd_evaluate` | `service-2` 완료 | `DetokenizeOptions`, `EvaluateOptions`, `execute_detokenize`, `execute_evaluate` | `Detokenizer` 기반 CoNLL-U 공백 복원(`--outfile` 지원)과 공식 13종 UD `Evaluator::evaluate_conllu_with_options`(`-c`/`--counts`, `--no-single-root`, 시스템 파일 `"-"` stdin 지원)를 제공합니다(`DQ-80`, `DQ-84`). |
| `cmd_serve` · `cmd_client` | `service-2` 완료 | `ServeOptions`, `ServeModelArg`, `ClientOptions`, `execute_serve`, `execute_client` | `crates/udpipe-server/src/` 무변경 상태에서 `udpipe_server` 공개 API만 재사용하여 `DQ-78` 플래그 정본 기반 포그라운드 서버(`listening on http://<addr> ...` stderr flush)와 `UdpipeClient` 클라이언트(`--list-models`, `--encoding` 3종, `--chunk-bytes`, 단축 플래그)를 제공합니다(`DQ-80`, `DQ-84`). |
| `cmd_train` · `cmd_convert` (`feature = "train"`) | `service-2` 완료 | `FullTokenizerMode`, `TrainTokenizerOptions`, `TrainUdpipe2Options`, `TrainFullOptions`, `ConvertCliOptions`, `parse_train_device` | `train tokenizer`(`MultiwordSplitterTrainer` 기본 포함 + `pack_tokenizer_udpipe_file`), `train udpipe2`(`BundlePackager::write_bundle_file`), `train full`(`train_and_package_bundle`), `convert`(디렉토리 `convert_udpipe2_dir_to_file` 및 `--npz` + 명시적 `--mappings-json` `convert_udpipe2_npz_to_bundle`)를 제공합니다. `train` 미활성 빌드에서는 `--features train` 안내를 stderr에 출력하고 종료 코드 `2`로 종료합니다(`DQ-81`, `DQ-84`). |
| 최종 파사드 · 예제 · `README.md` | `service-2` 완료 | `src/lib.rs`, `examples/basic_pipeline.rs`, `examples/train_and_bundle.rs`, `crates/udpipe-server/examples/rest_server_client.rs`, `README.md` | 최상위 `src/lib.rs`에 `Udpipe2Manifest`, `JsonValue`, `METRIC_NAMES`를 승격하고 기본 추론·평가 및 `#[cfg(feature = "train")]` 실행 doctest를 완비했으며, 3종 실행 예제와 루트 `README.md`로 6개 아크 전체 사용 표면을 마감했습니다(`DQ-6`, `DQ-82`, `DQ-84`). |

---

## 11. 모델 아티팩트 및 포맷 전략

1. **기존 `.udpipe` 토크나이저 파일 직접 적재 (`DQ-8`, `DQ-17`)**:
   - 사용자가 기존에 보유한 `.udpipe` 모델 파일을 외부 변환 도구 없이 그대로 적재할 수 있도록 `UdpipeContainer`가 최상위 헤더와 섹션 1을 직접 판독합니다.
   - 원본 저장소 실측 결과 `.udpipe` 파일은 섹션 1에 토크나이저(`CZECH=0`, `GENERIC=2`, `GRU=3`; `ENGLISH=1`은 원본에서도 직렬화 미지원)와 다중어 분리기를 먼저 배치하고, 섹션 2(`num_taggers`)와 섹션 3(`has_parser`)을 뒤에 배치합니다. 이 구조 덕분에 레거시 태거·파서 가중치를 전혀 해석하지 않고도 토크나이저 섹션만 안전하게 추출할 수 있습니다.
   - 테스트 및 토크나이저 전용 모델 패키징을 위해 `UdpipeContainer::to_tokenizer_only_bytes`는 섹션 1 뒤에 `num_taggers = 0`, `has_parser = 0`의 2바이트 종결부(`[0x00, 0x00]`)를 기록합니다.
2. **UDPipe 2 네이티브 번들 포맷 (`DQ-8`, `DQ-14`, `DQ-40`, `DQ-48`, `O-2`, `term:udpipe-bundle`)**:
   - TensorFlow 체크포인트와 `mappings.pickle`을 대체하는 무의존성 Rust 모델 아카이브 포맷(`UDPipe Native Bundle` v1)은 `crates/udpipe-neural/src/bundle.rs`가 단일 정본으로 소유하며 후속 `training` 아크(`crates/udpipe-train`)와 공유합니다.
   - **24바이트 고정 헤더**: 8바이트 매직(`b"UDPIPE2\0"`), `u32 LE` 버전(`1`), `u32 LE` 예약 플래그(`0`, 미지 비트 거부), 그리고 헤더 직후 페이로드 전체의 64비트 FNV-1a 체크섬(`u64 LE`)으로 구성합니다.
   - **5개 페이로드 섹션**: ① `manifest_json` (`u32 LE` 길이 + UTF-8 `Udpipe2Manifest` JSON), ② `mappings_json` (`u32 LE` 길이 + UTF-8 `DatasetMappings` JSON), ③ 선택적 `consistent_feats` (`has: u8` + `[num_upos: u32 LE, num_feats: u32 LE, data: [u8; num_upos * num_feats]]`), ④ 선택적 내장 `.udpipe` 토크나이저 바이트 (`has: u8` + `u32 LE` 길이 + 원시 바이트), ⑤ 사전순 정렬된 정규 `f32` 텐서 디렉토리로 구성합니다.

### 원본 `udpipe2.py` 아티팩트 대 `UDPipe Native Bundle` v1 정본 매핑 (`DQ-53`, `O-2`)

원본 `udpipe2.py::construct()`(`tf.compat.v1` 그래프 모드, `tf.train.Saver`가 236줄에서 옵티마이저 변수 선언 이전에 생성되어 추론 변수만 저장)의 TensorFlow 체크포인트 변수명, `udpipe2_dataset.py`의 프로토콜 3 `mappings.pickle`, 그리고 gzip 압축 `.npy` `consistent_feats.table`은 다음 정본 규칙에 따라 `UDPipe Native Bundle` v1으로 1:1 매핑합니다. `training-3`에서 구현한 `crates/udpipe-train/src/convert/` 오프라인 1회 변환 모듈(`DQ-68`, `DQ-70`, `DQ-72`, `O-2` 소비 닫힘)은 이 매핑을 단일 정본으로 따릅니다.

1. **`tf.layers.dense` 전역 자동 번호 부여 규칙 (`udpipe2.py:145-218`)**:
   - `construct()` 안의 모든 `tf.layers.dense(...)` 호출은 `name` 인자를 생략하므로 루트 그래프 스코프에서 단일 카운터 `d = 0, 1, 2, ...`가 증가하며 `dense_scope(0) = "dense"`, `dense_scope(d) = "dense_{d}"` (`d >= 1`) 스코프를 생성합니다.
   - 카운터 소비 순서는 ① `manifest.tags` 기재 순서대로 각 태그의 은닉 층 `tag_layers`개(`148`줄) 직후 출력 층 1개(`150`줄), ② `parse == 1`일 때 `head_deps` `parser_layers`개(`184`줄) -> `head_roots` `parser_layers`개(`187`줄), ③ `deprel_deps` `max(1, parser_layers)`개(`208`·`210`줄) -> `deprel_roots` `max(1, parser_layers)`개(`216`·`218`줄) 순서로 고정됩니다(`parser_layers == 0`이어도 Deprel 의존어·지배어 첫 층 `l = 0`은 각 1개씩 생성됩니다).
2. **원본 TensorFlow 체크포인트 변수명 대 `UDPipe Native Bundle` v1 정규 텐서명 매핑 표**:

| 생성 조건 (`udpipe2.py` 줄) | 원본 TF 체크포인트 변수명 | 형상 (Shape) | `UDPipe Native Bundle` v1 정규 텐서명 |
|---|---|---|---|
| `we_dim > 0` (`85-86`) | `word_embeddings` | `[num_words, we_dim]` | `embeddings.word` |
| `cle_dim > 0` (`90`) | `character_embeddings` | `[num_chars, cle_dim]` | `embeddings.char` |
| `cle_dim > 0` (`93-95`, `scope=None` -> 기본 `bidirectional_rnn`) | `bidirectional_rnn/{fw\|bw}/gru_cell/{gates\|candidate}/{kernel\|bias}` | `[2*cle, 2*cle\|cle]` / `[2*cle\|cle]` | `cle.gru.{fwd\|bwd}.{gates\|candidate}_{kernel\|bias}` |
| `variants > 1 && variant_dim > 0` (`106-107`) | `variant_embeddings` | `[num_variants, variant_dim]` | `embeddings.variant` |
| `i in 0..rnn_layers` (`122-126`, 명시 스코프) | LSTM: `word-level-rnn-{i}/{fw\|bw}/lstm_cell/{kernel\|bias}`<br>GRU: `word-level-rnn-{i}/{fw\|bw}/gru_cell/{gates\|candidate}/{kernel\|bias}` | `[in+H, 4H]` / `[4H]`<br>`[in+H, 2H\|H]` / `[2H\|H]` | LSTM: `shared.rnn.{i}.{fwd\|bwd}.{kernel\|bias}`<br>GRU: `shared.rnn.{i}.{fwd\|bwd}.{gates\|candidate}_{kernel\|bias}` |
| `i in 0..rnn_layers_tagger` (`137-141`, 명시 스코프) | LSTM: `word-level-rnn-tag-{i}/{fw\|bw}/lstm_cell/{kernel\|bias}`<br>GRU: `word-level-rnn-tag-{i}/{fw\|bw}/gru_cell/{gates\|candidate}/{kernel\|bias}` | 상동 | LSTM: `tagger.rnn.{i}.{fwd\|bwd}.{kernel\|bias}`<br>GRU: `tagger.rnn.{i}.{fwd\|bwd}.{gates\|candidate}_{kernel\|bias}` |
| `tag in manifest.tags`, `l in 0..tag_layers` (`145-148`) | `{dense_scope(d)}/{kernel\|bias}` | `[H, H]` / `[H]` | `tagger.{slug}.dense.{l}.{kernel\|bias}` (`slug = tag.lower()`) |
| `tag in manifest.tags` 출력 (`149-150`) | `{dense_scope(d)}/{kernel\|bias}` | `[H(+2*cle if LEMMAS), num_tags]` / `[num_tags]` | `tagger.{slug}.output.{kernel\|bias}` |
| `parse && rnn_layers == 0`, `tag in [UPOS, XPOS, FEATS]` (`164-168`) | `UPOS_embeddings`, `XPOS_embeddings`, `FEATS_embeddings` | `[num_tag, 128]` | `parser.tag_embed.{upos\|xpos\|feats}` |
| `parse`, `i in 0..rnn_layers_parser` (`172-176`, 명시 스코프) | LSTM: `word-level-rnn-parser-{i}/{fw\|bw}/lstm_cell/{kernel\|bias}`<br>GRU: `word-level-rnn-parser-{i}/{fw\|bw}/gru_cell/{gates\|candidate}/{kernel\|bias}` | `[in+H, ...]` | LSTM: `parser.rnn.{i}.{fwd\|bwd}.{kernel\|bias}`<br>GRU: `parser.rnn.{i}.{fwd\|bwd}.{gates\|candidate}_{kernel\|bias}` |
| `parse`, `l in 0..parser_layers` (`183-184`) | `{dense_scope(d)}/{kernel\|bias}` | `[H, H]` / `[H]` | `parser.arc.dep_dense.{l}.{kernel\|bias}` |
| `parse`, `l in 0..parser_layers` (`186-187`) | `{dense_scope(d)}/{kernel\|bias}` | `[H, H]` / `[H]` | `parser.arc.head_dense.{l}.{kernel\|bias}` |
| `parse` (`189-191`) | `head_biaffine`, `head_deps_bias`, `head_roots_bias` | `[H, H]`, `[H]`, `[H]` | `parser.arc.biaffine.{weight\|dep_bias\|head_bias}` |
| `parse`, `l in 0..max(1, parser_layers)` (`208-210`) | `{dense_scope(d)}/{kernel\|bias}` | `l=0: [H, P]`, `l>=1: [P, P]` / `[P]` | `parser.deprel.dep_dense.{l}.{kernel\|bias}` |
| `parse`, `l in 0..max(1, parser_layers)` (`216-218`) | `{dense_scope(d)}/{kernel\|bias}` | `l=0: [H, P]`, `l>=1: [P, P]` / `[P]` | `parser.deprel.head_dense.{l}.{kernel\|bias}` |
| `parse` (`220-222`) | `deprel_biaffine`, `deprel_deps_bias`, `deprel_roots_bias` | `[P, num_deprels*P]`, `[P]`, `[P]` | `parser.deprel.biaffine.{weight\|dep_bias\|head_bias}` |

3. **`mappings.pickle` 및 `consistent_feats.table` 대응**:
   - 프로토콜 3 `mappings.pickle`(`udpipe2_dataset.py:230-244`)의 `_lr_allow_copy`, `_embeddings_size`, `_variant_map`(ID 오름차순 키 목록), 9종 `_factors[0..9]`(`with_root`, `characters`, `words`), 그리고 `_factors[0].alphabet`은 각각 `DatasetMappings` JSON(`format: "udpipe-dataset-mappings"`, `version: 1`)의 `allow_copy_lemma_rule`, `embeddings_size`, `variants`, `factors`, `char_vocab`으로 1:1 변환합니다.
   - `<model_dir>/consistent_feats.table`(`gzip` + `np.save(..., allow_pickle=False)`, 2차원 C-order `bool` 행렬 `[num_upos, num_feats]`)은 압축을 해제해 번들 섹션 3(`[num_upos: u32 LE, num_feats: u32 LE, data: [u8; num_upos * num_feats]]`)으로 변환합니다.

---

## 12. 거버넌스, 검증 파이프라인 및 이연 현황

### 결정 원장과 이원 feature 10단계 `cargo xtask ci` (`DQ-85`, `DQ-87`, `DQ-89`~`DQ-94`)

- **결정 원장 (`docs/decisions/`)**: 불변식(`invariants.json`, 2건), 설계 결정(`decisions.json`, 94건: `DQ-1`~`DQ-94`), 조건부 이연(`deferred.json`, 5건), 기각 설계안(`rejected.json`, 7건), 도메인 용어(`glossary.json`, 10건)의 5종 JSON 레지스터(총 118건)와 규격 문서 `docs/decisions/SPEC.md`가 설계 정본을 형성합니다.
- **이원 feature 10단계 자동 검증 (`cargo xtask ci`, `DQ-2`, `DQ-60`, `DQ-61`, `DQ-77`, `DQ-79`, `DQ-83`, `DQ-85`, `DQ-87`, `DQ-89`)**:
  1. `cargo fmt --all -- --check`: 전역 코드 서식 일관성을 검사합니다.
  2. `cargo clippy --workspace --all-targets -- -D warnings`: 기본 추론 빌드 프로필에서 모든 타깃(예제 포함) 경고를 오류로 차단합니다.
  3. `cargo clippy --workspace --all-targets --features udpipe-resf/train,udpipe-resf-cli/train -- -D warnings`: 학습 활성 빌드 프로필에서 모든 타깃(학습 예제 및 CLI 학습 명령 포함) 경고를 오류로 차단합니다.
  4. `cargo test --workspace`: 기본 추론 빌드 프로필에서 전 멤버 크레이트의 단위·통합 테스트를 실행합니다.
  5. `cargo test --workspace --features udpipe-resf/train,udpipe-resf-cli/train`: 학습 활성 빌드 프로필(`tests/train_facade.rs`, `udpipe-resf-cli` 학습·변환 통합 테스트 포함)에서 전 멤버 크레이트의 테스트를 실행합니다.
  6. `cargo test --doc --workspace`: 기본 추론 빌드 프로필의 모든 doctest를 명시적으로 실행 검증합니다.
  7. `cargo test --doc --workspace --features udpipe-resf/train,udpipe-resf-cli/train`: 학습 활성 빌드 프로필(`udpipe_resf::train` doctest 포함)의 모든 doctest를 명시적으로 실행 검증합니다.
  8. `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: `[workspace.lints.rustdoc] broken_intra_doc_links = "deny"`와 함께 기본 추론 빌드 프로필의 공개 문서 누락과 깨진 링크를 차단합니다(`[[bin]] name = "udpipe-resf"`의 `doc = false`로 `target/doc/udpipe_resf/` 충돌 방지).
  9. `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --features udpipe-resf/train,udpipe-resf-cli/train`: 학습 활성 빌드 프로필(`udpipe_resf::train`, `udpipe_resf_cli::{cmd_train,cmd_convert}` 포함)의 공개 문서 누락과 깨진 링크를 차단합니다.
  10. `cargo xtask check-ledger` 및 이중 `cargo tree` 격리 검증: 원장 5종의 스키마·식별자·번호 연속성, `deferred` 상태와 `close_reason` 상호 정합성, 모든 `.rs` 파일의 `// DD:<ID>` 표지 실존 여부, 프로덕션 소스 내 `unsafe`·금지 패턴 0건, `#[error("...")]` 내 `DD:` 표지 혼입 0건을 검증하고, ① `cargo tree -p udpipe-resf --edges normal`에서 `udpipe-resf-train`, `candle-core`, `udpipe-resf-server`, `udpipe-resf-cli` 각 0건, ② `cargo tree -p udpipe-resf-cli --edges normal`에서 `udpipe-resf-train`, `candle-core` 각 0건임을 기계적으로 검증합니다.
- **실전 배포 모델 호환성 검증 (`DQ-86`, `DQ-88`)**: `crates/udpipe-neural/src/wembedding.rs`의 루프백 모의 HTTP 서버 테스트는 완전한 HTTP 헤더·`Content-Length` 프레임 수신과 정상 write-half `shutdown`으로 안정화(디버그·릴리스 각 20회 연속 통과)되었으며, LINDAT/CLARIAH-CZ 공식 UDPipe 2 배포 모델(Hičkok 체코어 모델 `czech-hickok-261120.model`, 53개 TF 변수·프로토콜 3 `mappings.pickle`·동봉 `cs_fictree.tokenizer`)에 대한 릴리스 통합 CLI `udpipe-resf` 3단계 스모크 테스트(공식 `.tokenizer` 직접 적재 → 오프라인 `convert` → 변환 번들 추론 및 `evaluate` 13종 100.00%)를 완료했습니다.
- **공개 문서 고도화, `1.0.0` 패키징 및 역순 드라이런 (`DQ-90`~`DQ-94`)**: 공개 대상 8개 크레이트의 `//!`·`///` 문서 주석과 9개 공개 마크다운(`README.md`, `CHANGELOG.md`, 하위 7개 `README.md`)을 영문 기술 문체 및 4단 계약 구조로 정비해 내부 원장 표지·AI 클리셰·이모지·가변 수치·언어 태그 누락 각 0건을 검증했습니다. 전 8개 크레이트 `cargo package --list`에서 manifest 경고 0건과 루트 타르볼 내 `docs/`·`.cargo/`·`.gitignore` 0건(`LICENSE`·`README.md`·`CHANGELOG.md` 포함)을 확인했고, `cargo publish --workspace --dry-run`으로 의존성 역순(`udpipe-resf-infra` → `udpipe-resf-cli`, `xtask` 자동 제외) 패키징 및 임시 레지스트리 컴파일 검증을 통과했습니다. 실제 `crates.io` 업로드와 `v1.0.0` Git 태깅은 종결 이후 별도 승인 단계로 분리합니다.

### 조건부 이연 항목 현황

| 이연 ID | 상태 | 대상 영역 및 소비 시점 |
|---|---|---|
| `O-1` | **닫힘 (`소비`)** | `.udpipe` 바이너리 컨테이너 코덱, 순수 안전 Rust raw LZMA1, 모델 버전 헤더 및 레거시 섹션 안전 스킵 구현. `infra-2`에서 `DQ-15`, `DQ-16`, `DQ-17` 구현으로 소비되어 닫혔습니다. |
| `O-2` | **닫힘 (`소비`)** | UDPipe 2 네이티브 번들 포맷 사양 및 오프라인 1회 변환 도구. `neural-2`의 `DQ-48`(`UDPipe Native Bundle` v1 포맷), `neural-3`의 `DQ-53`·`DQ-55`(정본 매핑 확정), 그리고 `training-3`의 `DQ-68`·`DQ-69`·`DQ-72`(순수 안전 Rust `convert` 오프라인 변환 모듈 및 `bundle_pack` 정식 패키저) 구현으로 소비되어 닫혔습니다. |
| `O-3` | **닫힘 (`소비`)** | 체코어 PDT-C 모델용 선택적 MorphoDiTa 형태소 사전 사후 중의성 해소 경계. `neural-2`에서 `DQ-47`(`MorphoDictionary` 트레이트, `InMemoryMorphoDictionary`, 사후 중의성 해소 엔진) 구현으로 소비되어 닫혔습니다. |
| `O-4` | **닫힘 (`철회`)** | 별도 사후 저정밀도 경량화 및 실행 프로파일 도입 항목은 `neural-1`에서 `DQ-40`(순수 안전 Rust `f32` 단일 정본화)으로 프로젝트 범위에서 제외하여 철회 닫힘으로 처분되었습니다. |
| `O-5` | 살아 있음 | 코어 외부의 선택적 로컬 Transformer `WEmbeddingProvider` 크레이트 확장 (`service` 아크 종결 이후 발화 예정). |
