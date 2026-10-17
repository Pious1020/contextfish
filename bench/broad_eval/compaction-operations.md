# Broad-Eval Compaction Operations

- First started: `2026-10-14T05:47:21.386185+00:00`
- Latest finish: `2026-10-14T05:58:30.949440+00:00`
- Selection: `Phase-A arms whose name ends with ordinary, with regular record.json present and both non-symlink workspace/grader_checkout roots present at selection time`
- Latest eligible selection: 28
- Arms with a successful verified archive and prune: 28

## Filesystem space

- Before first attempt: `16125566976` bytes free; `Filesystem      Size    Used   Avail Capacity iused ifree %iused  Mounted on
/dev/disk3s5   460Gi   417Gi    15Gi    97%    9.3M  157M    6%   /System/Volumes/Data`
- Before retry: `11787280384` bytes free; `Filesystem      Size    Used   Avail Capacity iused ifree %iused  Mounted on
/dev/disk3s5   460Gi   421Gi    11Gi    98%    9.6M  115M    8%   /System/Volumes/Data`
- Latest after: `14677151744` bytes free; `Filesystem      Size    Used   Avail Capacity iused ifree %iused  Mounted on
/dev/disk3s5   460Gi   418Gi    14Gi    97%    9.2M  143M    6%   /System/Volumes/Data`

## Per-attempt results

| Arm | Attempt start UTC | Archive status | Verification | Prune status | Attempt finish UTC | Archive bytes | Archive SHA-256 |
|---|---|---|---|---|---|---:|---|
| `phase-a/django__django-10914/attempts/django__django-10914/attempt-001/01-ordinary` | 2026-10-14T05:47:21.395301+00:00 | aborted_before_verification | no | not_run_archive_unverified | 2026-10-14T05:53:09.729849+00:00 |  | `` |
| `phase-a/django__django-10914/attempts/django__django-10914/attempt-001/01-ordinary` | 2026-10-14T05:55:09.323344+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:55:20.377876+00:00 | 39829917 | `b6276eb5d1c2eb8aa3e7fa617da50040ea70d6c8fa5041f6cab7c0cb2b77a914` |
| `phase-a/django__django-10924/attempts/django__django-10924/attempt-001/01-ordinary` | 2026-10-14T05:55:20.379182+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:55:31.978141+00:00 | 40243500 | `4b4f16806de16b3cc61175fd6781478b7ac942f78d38f6ee10012427467865d9` |
| `phase-a/django__django-11001/attempts/django__django-11001/attempt-001/01-ordinary` | 2026-10-14T05:55:31.979462+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:55:42.384750+00:00 | 40249212 | `ddde700fbaf727581d9b772e7e9866860b72b8a7c6778693dba627181d12305c` |
| `phase-a/django__django-11019/attempts/django__django-11019/attempt-001/01-ordinary` | 2026-10-14T05:55:42.386495+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:55:54.528498+00:00 | 39832820 | `604fec4da70372dc5d5e821cb00f4a40968a68446cd390f5a311d9a31d3588be` |
| `phase-a/django__django-11039/attempts/django__django-11039/attempt-001/01-ordinary` | 2026-10-14T05:55:54.530170+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:56:05.105458+00:00 | 39862702 | `ac9d631ffcdc703b976eef7a079ae64c42502c0c09a90f585aea33d0f72c885f` |
| `phase-a/django__django-11049/attempts/django__django-11049/attempt-001/01-ordinary` | 2026-10-14T05:56:05.106468+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:56:15.376649+00:00 | 39848102 | `499b92a2143c868af8ce7a16fcac2103325f30b9c8cf94a606f45cf94a7a5212` |
| `phase-a/django__django-11099/attempts/django__django-11099/attempt-001/01-ordinary` | 2026-10-14T05:56:15.378122+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:56:25.299579+00:00 | 39895631 | `558748c05a68ed68a907005414e7fc31650ba50472b3ebac4bf60b84d0685d9b` |
| `phase-a/django__django-11133/attempts/django__django-11133/attempt-001/01-ordinary` | 2026-10-14T05:56:25.303339+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:56:39.140818+00:00 | 39895385 | `a44490e953784377b8fc6c045f0a347703b4cc6433d0e2aab2c057f1dde216b7` |
| `phase-a/django__django-11179/attempts/django__django-11179/attempt-001/01-ordinary` | 2026-10-14T05:56:39.141960+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:56:48.485091+00:00 | 40209655 | `b1bd10767a160eac345268b94ea9167bdf8a1f46639519a481df7738070ceb75` |
| `phase-a/django__django-11283/attempts/django__django-11283/attempt-001/01-ordinary` | 2026-10-14T05:56:48.486726+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:56:57.729853+00:00 | 40241967 | `1af335206ed75cb2ef94df4657646a4e7f99841f779f87417c90294561b50d79` |
| `phase-a/sphinx-doc__sphinx-10325/attempts/sphinx-doc__sphinx-10325/attempt-001/02-ordinary` | 2026-10-14T05:56:57.730575+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:02.866159+00:00 | 26272790 | `1b56dc51d66c8d5cc6dbb5eaba0cacddc1c12df48583355e67567e09a40351e5` |
| `phase-a/sphinx-doc__sphinx-11445/attempts/sphinx-doc__sphinx-11445/attempt-001/02-ordinary` | 2026-10-14T05:57:02.866957+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:08.131042+00:00 | 26251194 | `0cfcfbd92dcf6c584b91f4788d18d3f536d6ab0598ef8f2b352865e3d18dc01b` |
| `phase-a/sphinx-doc__sphinx-7686/attempts/sphinx-doc__sphinx-7686/attempt-001/02-ordinary` | 2026-10-14T05:57:08.131752+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:12.989300+00:00 | 23353311 | `d0ef50fd01affb4a41e3020ec720b0736bf2561ae46222736df11b59a0177a72` |
| `phase-a/sphinx-doc__sphinx-7738/attempts/sphinx-doc__sphinx-7738/attempt-001/02-ordinary` | 2026-10-14T05:57:12.991004+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:17.701677+00:00 | 23367145 | `f86cfe34b6e470de30e4165bf771115cd57e53f7d32e9ba79bebec263b603748` |
| `phase-a/sphinx-doc__sphinx-7975/attempts/sphinx-doc__sphinx-7975/attempt-001/02-ordinary` | 2026-10-14T05:57:17.702606+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:22.307750+00:00 | 23550399 | `7830a08351bab0bab8a09099d2bf49c318b2e8077cce396559d083db1b0e478a` |
| `phase-a/sphinx-doc__sphinx-8273/attempts/sphinx-doc__sphinx-8273/attempt-001/02-ordinary` | 2026-10-14T05:57:22.309050+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:27.109430+00:00 | 23599772 | `b45e92619fbc689d33604e905d56e9eb932928fd68222d485bcfd060c911ddb3` |
| `phase-a/sphinx-doc__sphinx-8282/attempts/sphinx-doc__sphinx-8282/attempt-001/02-ordinary` | 2026-10-14T05:57:27.110187+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:32.092098+00:00 | 23623203 | `ae2d262f19b34a1f3a2a4074b82fe712f8c7f5f70445ea1a45d7d2b44f10907a` |
| `phase-a/sphinx-doc__sphinx-8435/attempts/sphinx-doc__sphinx-8435/attempt-001/02-ordinary` | 2026-10-14T05:57:32.093691+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:37.028071+00:00 | 23670046 | `116d7dd06306eae0c26c331985f60c85eb69bce7274abafa9c6baf2636f0da2c` |
| `phase-a/sphinx-doc__sphinx-8474/attempts/sphinx-doc__sphinx-8474/attempt-001/02-ordinary` | 2026-10-14T05:57:37.028825+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:41.814679+00:00 | 23683176 | `25044e7d19d78de0e33924d8327648c89cd0f806264fe2805a681d2f64ca532a` |
| `phase-a/sympy__sympy-11400/attempts/sympy__sympy-11400/attempt-001/03-ordinary` | 2026-10-14T05:57:41.815879+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:46.666370+00:00 | 21851723 | `613326c7a020daf1b5bf8a1227913c3029b0af3b6f636761e507720a5cc51cba` |
| `phase-a/sympy__sympy-11870/attempts/sympy__sympy-11870/attempt-001/03-ordinary` | 2026-10-14T05:57:46.667064+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:51.920305+00:00 | 25904471 | `cb91a83b856d32e92a6f81bfd1152cf0b41a95de882a1c57d02fc094b34427ba` |
| `phase-a/sympy__sympy-11897/attempts/sympy__sympy-11897/attempt-001/03-ordinary` | 2026-10-14T05:57:51.921268+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:57:56.233872+00:00 | 22222658 | `32a76b912b4e8ea9fc375462163fa3c2541af000bc2af700018cd95628c1ebeb` |
| `phase-a/sympy__sympy-12171/attempts/sympy__sympy-12171/attempt-001/03-ordinary` | 2026-10-14T05:57:56.234968+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:58:00.438128+00:00 | 22349315 | `e818a9d5f342f7d0e46883d57d9e779e3baf527aa27b65c89943da8bdfe9d690` |
| `phase-a/sympy__sympy-12236/attempts/sympy__sympy-12236/attempt-001/03-ordinary` | 2026-10-14T05:58:00.439540+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:58:05.066719+00:00 | 22353558 | `ab81f0ee82ff1d764145227c1fcbae27e105d716caaa87bc752ea4d8d0e5443a` |
| `phase-a/sympy__sympy-12419/attempts/sympy__sympy-12419/attempt-001/03-ordinary` | 2026-10-14T05:58:05.076610+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:58:13.038910+00:00 | 22417097 | `65e4a402962eb80861a85f19d0a6f28658abc49914436c30095bb89e37f8dc4d` |
| `phase-a/sympy__sympy-12454/attempts/sympy__sympy-12454/attempt-001/03-ordinary` | 2026-10-14T05:58:13.040374+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:58:21.951852+00:00 | 22421049 | `962e9cd6bdc5e79a615df82b8eb977c4eebbd2b7095c3e326252ba43449dad3e` |
| `phase-a/sympy__sympy-12481/attempts/sympy__sympy-12481/attempt-001/03-ordinary` | 2026-10-14T05:58:21.956697+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:58:26.477502+00:00 | 22440896 | `e2f1b972274f924dc2a533a6ce1e5ec7c7308f228ab998890658ceb8226cf39f` |
| `phase-a/sympy__sympy-13031/attempts/sympy__sympy-13031/attempt-001/03-ordinary` | 2026-10-14T05:58:26.478616+00:00 | archived_and_verified | yes | pruned_after_archive_verification | 2026-10-14T05:58:30.948363+00:00 | 22805887 | `5a48e13403426df74334be4eaa27f6b8acb46fd18f2d834c188c74bb3ca946fa` |

## Preservation and verification

The first attempt was interrupted before pruning after the initial gzip verifier proved too slow with backward seeks. Its original trees were preserved and its partial temporary archive was removed after confirming the archive process had exited. The helper now verifies in one streaming pass. Subsequent archives are created and verified with `compact_attempts.py --archive-arm`; pruning runs only after `archived_and_verified`, and `--prune-arm --confirm-prune` rechecks the archive digest and all member hashes before removing the source roots.

Each selected arm had a regular `record.json` plus both non-symlink tree roots at selection time. Only Phase-A ordinary arms were selected. Arm-level request, prompt, pack, patch, record, agent metadata, runner logs, and grader logs remain in place. No patch contents were read or printed.
