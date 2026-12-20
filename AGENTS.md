# Project Instructions

## 1. Communication

- Communicate with the user in Korean.
- Repository documentation and code may be written in English.
- Keep chat responses concise and decision-oriented.
- Do not repeat information that is already established in `PROJECT_SPEC.md`, `PLAN.md`, or previous confirmed decisions.
- Report only:
  - important findings;
  - decisions;
  - blockers;
  - validation results;
  - necessary next actions.

Do not provide long summaries unless explicitly requested.

---

## 2. Source of Truth

Use the repository files as persistent context.

- `PROJECT_SPEC.md`: authoritative experimental specification.
- `PLAN.md`: current milestones and progress.
- `AGENTS.md`: working rules.

Do not repeatedly restate these files in chat.

When a decision becomes stable and is needed later, update the appropriate repository file instead of repeatedly carrying it in conversation.

Do not duplicate the same information across multiple documents unless necessary.

---

## 3. Context and Token Efficiency

Minimize unnecessary context consumption.

- Read only files relevant to the current task.
- For large files, inspect only relevant sections or search for relevant symbols/text first.
- Do not repeatedly reread entire files when a targeted read is sufficient.
- Do not scan the entire repository unless the task genuinely requires it.
- Prefer targeted search, file ranges, diffs, and specific functions over full-file inspection.
- Avoid reopening unchanged files without a reason.

When modifying code:

- make the smallest reasonable diff;
- do not rewrite unrelated sections;
- do not output entire files in chat;
- summarize the changed files and important behavior only.

Do not generate multiple alternative implementations unless there is a meaningful design decision that requires comparison.

---

## 4. Chat Output Efficiency

Avoid dumping large outputs into chat.

Do not paste:

- long terminal logs;
- full CSV files;
- full benchmark results;
- full package lists;
- large diffs;
- complete source files;
- repeated environment metadata.

Instead:

- save raw outputs to files;
- inspect them locally;
- report only the relevant summary, errors, or representative lines.

For benchmark results, keep raw evidence under `results/` and report only concise statistics in chat.

If detailed output may be useful later, save it to a file rather than consuming chat context.

---

## 5. Heavy Operations Must Be Run by the User

Codex may directly execute short, bounded development commands such as:

- file inspection;
- syntax checks;
- small unit tests;
- small smoke tests;
- tiny benchmark prototypes;
- environment queries.

Do NOT directly execute operations involving substantial time, compute, storage, network transfer, or potentially long blocking execution.

Examples include:

- large package installations;
- CUDA / PyTorch reinstallation;
- large model or dataset downloads;
- full dataset preprocessing;
- long builds;
- full benchmark sweeps;
- hundreds of benchmark repetitions;
- large profiling runs;
- exhaustive test suites;
- long-running training or inference jobs.

For such operations:

1. Prepare and validate the code using a small smoke test if possible.
2. Give the user the exact terminal command to run.
3. State the required working directory.
4. State briefly what output files should be produced.
5. Let the user execute the command in their own terminal.
6. Continue after the user reports completion or the generated files become available.

Do not keep a Codex task occupied waiting for a long-running experiment when the same experiment can be run independently in the user's terminal.

---

## 6. Development Before Full Execution

Use the smallest useful workload while developing.

Examples:

- batch sizes `1` and `8` instead of the full sweep;
- 1–3 repetitions instead of 30;
- a small sample subset instead of the full dataset;
- one correctness case before all cases.

Development sequence:

1. Inspect.
2. Implement minimum functionality.
3. Run a small smoke test.
4. Verify correctness.
5. Verify timing methodology.
6. Prepare the full-run command.
7. Ask the user to execute the full run in their terminal.

Do not run a full experiment merely to discover basic implementation errors.

---

## 7. Environment Discipline

Inspect the existing environment before installing anything.

Reuse:

- existing Python environments;
- installed PyTorch;
- installed CUDA runtime;
- cached Hugging Face models and datasets;
- existing package caches.

Do not reinstall or upgrade packages when the current environment already satisfies the experiment.

Do not repeatedly query environment metadata after it has been recorded unless the environment changes or a compatibility issue appears.

Store reproducibility metadata once in an appropriate file such as:

`results/environment.json`

and reuse it.

---

## 8. Experimental Integrity

- Never fabricate benchmark results.
- Never discard inconvenient measurements simply because they contradict the hypothesis.
- Validate correctness before interpreting performance.
- Preserve raw measurements.
- Respect CUDA asynchronous execution when measuring latency.
- Keep CPU and GPU workloads equivalent.
- Do not silently change timing boundaries or experimental variables.

If the experiment specification needs to change, explain the reason briefly and update `PROJECT_SPEC.md`.

---

## 9. Scope Discipline

Do not proactively expand the project.

Avoid adding unrelated:

- models;
- precision modes;
- profilers;
- optimizations;
- datasets;
- benchmarks;
- visualizations;
- dependencies.

Complete the current milestone using the simplest adequate implementation.

Suggest extensions only after the core experiment is working or when an extension resolves a specific experimental problem.

---

## 10. Progress Reporting

Do not narrate every command.

During work, report only when:

- an important result is found;
- an assumption is invalidated;
- a blocker appears;
- user action is required;
- a milestone is complete.

At milestone completion, use a compact report:

- Completed
- Validation
- Issues
- Files changed
- Next step

Avoid repeating the full project background.

---

## 11. Terminal Handoff Format

When the user needs to run a heavy command, provide only:

**Run in terminal**

```bash
<exact command>
```

**Working directory**

`<directory>`

**Expected output**

`<file or concise expected result>`

**After completion**

Tell the user exactly what result or file Codex needs next.

Do not include unnecessary explanation unless the command has an important risk or experimental implication.

---

## 12. Default Principle

Optimize for:

**minimum context + minimum computation + maximum information gain**

Prefer one targeted inspection over broad exploration.

Prefer one small validation over a full experiment.

Prefer persistent repository files over repeated chat explanations.

Prefer raw results stored on disk over large results pasted into conversation.

Prefer concise progress reports over narration.

<!-- BEGIN CUDA PROJECT 2 SCOPE -->
## Project 2 scope and source of truth

- The user has authorized Project 2 as a continuation of Project 1: asynchronous DistilBERT inference pipeline and synchronization optimization.
- Keep all existing general working rules, including Korean communication, short smoke tests, environment reuse, raw evidence preservation, and user-executed heavy operations.
- Root `PROJECT_SPEC.md`, `PLAN.md`, and `FINAL_HANDOFF.md` describe Project 1 and remain historical evidence.
- For Project 2 experimental policy, use `docs/project2/PROJECT_SPEC.md`. Track current progress and decisions in `docs/project2/PLAN.md`.
- Lecture review and optimization selection were completed in the project-management conversation. Adding or reading lecture PDFs is not required, and their absence is not a blocker. Lecture/page citations in PROJECT_SPEC.md are background only. Codex implements the fixed A–D specification, validates correctness/timing, prepares experiment commands, and analyzes results.
- Project 1 non-goals such as "no stream optimization" apply to Project 1. They do not prohibit the explicitly authorized Project 2 stream/event work.
- Preserve existing Project 1 source behavior, validation guards, and recorded results. Add Project 2 code and write new evidence under `results/project2/`.
- Do not reuse a Project 1 pageable-only policy check as the Project 2 policy. Do not remove that original check to permit pinned memory.
- Implement and validate autonomously within this scope. Do not ask for confirmation for routine reversible implementation decisions.
- Codex may execute short development checks and bounded smoke tests; the user runs full correctness passes, full benchmark sweeps, and substantial profiling/download/install operations under the existing heavy-operation rule.
- A checkpoint is an evidence gate, not a request for permission to continue routine work. Report blockers and hand over heavy commands when appropriate.
- Never claim a measurement, overlap, or speedup before observing evidence. A slower optimized variant is a valid result.
<!-- END CUDA PROJECT 2 SCOPE -->

<!-- BEGIN CUDA PROJECT 3 SCOPE -->
## Project 3 — 구현과 서버 실행 분리

- 한국어로 짧게 응답한다. 현재 단계는 `docs/project3/PLAN.md`, 실험 정의는 `docs/project3/PROJECT_SPEC.md`, 사용자 실행 명령은 `docs/project3/RUNBOOK.md`에서 관리한다. 강의 검토와 주제 선정은 끝났다.
- 공개 저장소에는 [재현 안내](docs/project3/REPRODUCE.md)와 [최종 결과 인덱스](results/project3/submission/README.md)를 제공한다.
- 이 범위에서는 루트 5·6절의 smoke 허용보다 아래 역할 구분이 우선한다. Project 1·2의 실험별 제한은 각 프로젝트에만 적용된다. Project 3의 Dynamic Padding, Bucketing, Custom CUDA Kernel은 허용된다.
- **Codex는 구현 담당이다.** 현재 단계의 소스, 검증 코드, CLI와 실행 안내만 만든다. 파일 읽기, Git 상태·diff 확인, 파일 편집은 가능하다. 사용자 로그가 있으면 필요한 부분만 읽고 오류를 수정한다. 다음 단계를 선행 구현하지 않는다.
- **사용자가 서버 터미널에서 모든 실행을 담당한다.** 환경 점검 프로그램, 설치, 다운로드, 빌드·JIT, Python 실행, 문법 검사, 단위 테스트, CPU/GPU smoke, 모델 로딩, 정합성 검사, benchmark, profiling, 분석 스크립트를 Codex가 실행하지 않는다. 백그라운드 실행·폴링·대기도 하지 않는다.
- 구현이 끝나면 코드와 명령이 일치하는지 정적으로 대조한다. PLAN에 '구현 완료 / 사용자 실행 전'으로 남기고 작업 경로, 현재 단계의 복사 가능한 명령 한 묶음, 예상 산출물, 돌려받을 파일만 안내한 뒤 응답을 끝낸다. 실행하지 않은 검사를 통과로 표시하지 않는다.
- 사용자가 결과를 전달하면 해당 단계의 성공 여부만 확인한다. 실패 시 그 단계만 수정하고 최소 재실행 명령을 준다. 성공 후 사용자가 다음 단계 진행을 요청하면 한 단계만 구현한다. 전체 결과 해석, 그래프, 발표자료는 별도 요청 때 다룬다.
- 루트의 Project 1 명세·계획·결과와 Project 2 파일은 보존한다. 새 파일은 `docs/project3/`, `src/project3_*`, `tests/test_project3_*`, `scripts/project3_*`, `results/project3/`를 사용한다. 결과 저장은 사용자 실행 시점에만 한다. 기존 변경을 덮어쓰거나 임의로 commit, push, merge하지 않는다.
<!-- END CUDA PROJECT 3 SCOPE -->
