# 결정 원장 명세 (`docs/decisions/SPEC.md`)

## 1. 목적과 레지스터 구성

`docs/decisions/`는 본 프로젝트의 코드에 직접 반영되는 불변식, 설계 결정, 조건부 이연, 기각 설계안, 도메인 용어를 단일 정본으로 관리한다. 각 파일은 최상위 JSON 배열(`[...]`) 구조를 사용한다.

| 파일 경로 | 레지스터 키 | 식별자 정규식 | 필수 필드 |
|---|---|---|---|
| `docs/decisions/invariants.json` | `invariants` | `^F-[1-9][0-9]*$` | `id`, `title`, `phase`, `statement`, `rationale`, `enforcement` |
| `docs/decisions/decisions.json` | `decisions` | `^DQ-[1-9][0-9]*$` | `id`, `title`, `phase`, `status`, `summary`, `rationale`, `affected_crates` |
| `docs/decisions/deferred.json` | `deferred` | `^O-[1-9][0-9]*$` | `id`, `title`, `phase`, `status`, `close_reason`, `trigger`, `summary`, `rationale` |
| `docs/decisions/rejected.json` | `rejected` | `^rej:[a-z0-9-]+$` | `id`, `title`, `phase`, `summary`, `rationale`, `alternative` |
| `docs/decisions/glossary.json` | `glossary` | `^term:[a-z0-9-]+$` | `id`, `term`, `phase`, `definition` |

## 2. 필드 값 규약

- `phase`: `<아크>-<n>` 형식(예: `infra-1`)의 절대 표기만 허용한다.
- `decisions[].status`: `"확정"` 또는 `"대체됨"`을 사용한다.
- `deferred[].status`: `"살아 있음"`, `"발화"`, `"닫힘"` 가운데 하나를 사용한다.
- `deferred[].close_reason`: `status`가 `"닫힘"`일 때는 `"소비"`, `"해소"`, `"철회"`, `"기각"` 가운데 하나여야 하며, 그 외 상태에서는 `null`이어야 한다.
- 모든 레지스터에서 `id`는 전역 유일해야 하며, `F-<n>`, `DQ-<n>`, `O-<n>`은 1부터 빈 번호 없이 순차 증가해야 한다.

## 3. 코드 표지(`// DD:<ID>`) 및 검증 계약

- Rust 소스 파일의 결정 표지는 `// DD:<ID> — <one-line English summary>` 형식을 따른다.
- `cargo xtask check-ledger`는 다음 다섯 가지를 검증한다.
  1. 5종 JSON 파일의 구문, 필수 필드, 식별자 문법, 중복 없음, 번호 연속성.
  2. `deferred.json`의 `status`와 `close_reason` 상호 정합성.
  3. 리포지토리 내 모든 `.rs` 파일의 `// DD:<ID>` 표지가 5종 원장에 실존하는 ID를 가리키는지 여부.
  4. 프로덕션 소스(`src/`, `#[cfg(test)]` 모듈 제외)에서 `unsafe`, `panic!`, `todo!`, `unimplemented!`, `.unwrap()`, `.unwrap_or_default()`, `// INVARIANT:` 없는 `.expect(` 사용 여부.
  5. 사용자 노출 에러 문자열(`#[error("...")]`) 내 `DD:` 표지 혼입 여부.
