# CLAUDE.md

Guidance for Claude Code (and human contributors) working in this repository.
[`README.md`](./README.md) is the user-facing overview; this file adds the
internals and conventions. Site-specific operational notes live in a private
overlay (`overlays/private/`, git-ignored) and are not part of the public repo.

## What this repo is

A scalable, Kubernetes-based training factory for medical-image segmentation
(nnU-Net v2 + TotalSegmentator): dataset conversion, queued multi-GPU training
(Kueue + KubeRay), MLflow tracking + model registry, and a QA viewer that
compares predictions against ground truth. See `README.md` for the architecture.

## Layout

- `src/modelfactory/` — the SDK/CLI (torch-free core; trainer code is lazy-imported).
  - `infra/` — `cluster.yaml` → k8s manifests (MIG + whole-GPU), the `modelfactory infra` CLI.
  - `datasets/` — `specs.py` (framework + public examples), `sources/` adapters, `convert.py`.
  - `jobs/`, `trainers/`, `planners/`, `inference/`, `qa/`, `analysis/`.
- `infra/` — Helm values + Kustomize manifests; optional Brev/GCE `cluster-repair`.
- `services/qa-viewer/` — the QA viewer image (Next.js web + FastAPI).
- `overlays/` — drop your own private datasets/specs here (see `overlays/README.md`).

## Conventions & non-negotiables (general)

1. **Never hardcode site-specific values.** Hostnames, node names, GPU layout,
   storage paths, and image tags are parameters in `cluster.yaml` /
   `FactoryConfig`, never literals. CI fails on a "forbidden-strings" gate.
2. **Keep the SDK core torch-free.** Anything importing `torch`/`nnunetv2` must
   be lazy-imported inside the function that needs it (see `cli.py`), and lives
   behind the `[trainer]` optional dependency.
3. **Kueue routing is a LABEL** (`kueue.x-k8s.io/queue-name`), not an annotation;
   manifests use `apiVersion: kueue.x-k8s.io/v1beta2`.
4. **Don't `pip install torch`** on top of the NGC PyTorch base image — it ships
   an H100-tuned torch/cuDNN/NCCL. The trainer Dockerfile installs `nnunetv2`
   with `--no-deps`.
5. **Infra changes must keep `tests/infra/` green** — those tests prove a
   generated manifest applies cleanly (no pod churn) against a reference cluster.
6. **Respect model-weight licensing** — TotalSegmentator MR weights are
   CC-BY-NC-SA (non-commercial). See `NOTICE` and `docs/licensing.md`.
7. **Don't symlink the SDK into nnUNet's site-packages.** Trainers/planners are
   discovered via the image-installed package + variant shims.

## Where to start

- Stand up a cluster: [`docs/bootstrap.md`](./docs/bootstrap.md).
- Convert data: [`docs/conversion.md`](./docs/conversion.md).
- Train: [`docs/training.md`](./docs/training.md). QA: [`docs/qa.md`](./docs/qa.md).
- Contribute: [`CONTRIBUTING.md`](./CONTRIBUTING.md).

<!-- RTMEDICAL_REPO_ENGINEERING_POLICY_BEGIN v1 2026-12-21 -->
## Política organizacional RTMedical — autonomia, CI e gestão de risco

Esta seção complementa as regras deste repositório para todos os agentes; não depende do repositório `rtmedical/agents`.
- **Autonomia:** execute tarefas e integrações autorizadas sem aprovações operacionais rotineiras. Preserve escopo Jira, permissões, suspensões e gates locais; registre decisões, evidências e bloqueios, avançando nas atividades independentes.
- **CI self-hosted:** utilize exclusivamente infraestrutura RTMedical autorizada e os labels vigentes do projeto. Não use runners GitHub-hosted como fallback nem contrate serviços.
- **Lotes:** antes de merges individuais, avalie PRs compatíveis e registre a decisão. Onde houver adoção aprovada da SSO-330, respeite seus pins, manifesto, proveniência e provas de árvore. A SSO-330 trata de integração em lotes e não substitui as demais políticas. Sem adoção local, mantenha o fluxo aprovado e proponha a mudança pelo processo do projeto.
- **Integração:** utilize a fila/orquestrador compartilhado quando disponível e autorizado, sem presumir sua implantação. Faça squash quando exigido pelo projeto, após testes e revisões obrigatórios; confira base/head e correspondência entre conteúdo validado e integrado, incluindo os gates pós-merge. Não faça push direto na branch principal, force-push ou bypass.
- **Rastreabilidade:** vincule ticket, PR, autores, commits, configuração, resultados e proveniência por alteração. Integração por composição não é merge individual fictício. Relate PASS, FAIL, BLOCKED ou NOT_RUN conforme evidência real.
- **Recursos:** evite execuções redundantes com reutilização verificável, preservando independência das validações, lockfiles, toolchains, limites de CPU/RAM/GPU/I/O e isolamento de caches. Gerencie worktrees conforme o procedimento local e limpe apenas recursos próprios/inativos, preservando alterações e evidências.
- **FMEA e riscos:** avalie o impacto de cada alteração sobre perigos, modos de falha e controles. Atualize FMEA e demais registros de risco quando aplicável, ou justifique a ausência de impacto; mantenha os vínculos risco → requisito → implementação/versão → verificação.
- **Gates de segurança:** batching, cache e autonomia não dispensam testes, regressões, revisões nem critérios do plano de risco/SGQ. Avalie interações entre PRs e valide a composição integrada; não afrouxe tolerâncias, goldens, referências ou critérios para obter aprovação.
- **Responsabilidades:** aceite de risco residual, mudanças de critérios e liberação do produto seguem os responsáveis e aprovações definidos no SGQ/procedimentos locais. CI verde, revisão de agentes ou merge não constituem validação clínica nem declaração de conformidade.

A regra local mais restritiva prevalece. Esta seção não autoriza operações clínicas nem amplia permissões.
<!-- RTMEDICAL_REPO_ENGINEERING_POLICY_END -->

<!-- RTMEDICAL_DOCS_ONLY_CI_BEGIN v1 2026-12-21 -->
### CI proporcional para instruções de agentes

- A autorização expressa do responsável nesta adoção permite uma via documental para diffs limitados a `CLAUDE.md` e `AGENTS.md`, sem alterações em código, workflows, dependências, configurações de produto ou artefatos gerados.
- Nesse escopo, builds, testes de produto, benchmarks, imagens e deploys não são necessários. Esta dispensa específica prevalece sobre exigências genéricas desses pipelines para qualquer alteração; não dispensa avaliação de risco, revisões nem aprovações de responsabilidade do SGQ.
- Mantenha as verificações leves de commit/Jira, escopo do diff, integridade das instruções, preservação das regras e rastreabilidade. Registre o impacto processual e os resultados reais. Se um skip total impedir o check remoto de commit, execute sua verificação local disponível e registre a evidência, sem declarar CI aprovado.
- Enquanto o CI não distinguir esse escopo, é permitido usar o mecanismo documentado de skip somente para estas mudanças, com a exceção registrada no ticket/PR. Não desabilite workflows globalmente, não forje checks e não contorne permissões ou proteções do servidor. Ao mudar o conteúdo fora do escopo, remova o skip e reavalie os gates.
- A extensão `.md` por si só não caracteriza baixo risco: esta via não se aplica automaticamente a FMEA, requisitos clínicos, IFU, critérios de aceitação, referências científicas ou documentos usados como entrada do produto. A implantação de filtros permanentes de CI exige alteração própria e verificada.

<!-- RTMEDICAL_DOCS_ONLY_CI_END -->
