# Commit IDs before 17 December 2026

The project's history was rewritten on 17 December 2026 to remove a folder path and a personal email address. Every commit got a new ID.
Dates, authors' names, messages and the order of commits are the same.

The guides and scripts use the new IDs. Recorded results, model configurations and locked study plans keep the IDs they were written with, so look those up here.

| Old ID | New ID |
|---|---|
| `00802c6` | `1aee40b` |
| `0c4c3b5` | `1fd082e` |
| `0c60692` | `2c27d29` |
| `133a4c9` | `7def0bf` |
| `21cbaa6` | Never part of `main` |
| `2f8307e` | `684131b` |
| `3dc5d01` | `10c52d9` |
| `43c28de` | `9a92205` |
| `442aaed` | `14feda6` |
| `44bc3f1` | Never part of `main` |
| `4dba3db` | `cb72ca5` |
| `4fe7b9c` | `0b45157` |
| `5066204` | `fc80b8c` |
| `51d95e9` | `0e29c9a` |
| `52083fc` | `99ceb15` |
| `5d89e89` | `7eb9e2a` |
| `62133d1` | `07169d2` |
| `6596429` | `2c3602f` |
| `6e44aa2` | `f1fbe4e` |
| `77002d8` | `af45e7a` |
| `88af9d9` | `0852f6e` |
| `94323d6` | `ea84684` |
| `9c41168` | `7f37c64` |
| `9ee85f6` | `a668eb7` |
| `a5860e6` | `8a959ca` |
| `ae21bdc` | `7dea0a7` |
| `b036790` | `ba01557` |
| `b37ea26` | `a178bf1` |
| `b941fb3` | `15b34e9` |
| `c3f8a0c` | `61bef97` |
| `c93394c` | `bf6bf60` |
| `d85852f` | `2592301` |
| `db73ea4` | `16320b4` |
| `e21ef35` | `f355d93` |
| `e79933d` | `b420161` |
| `e7b5f05` | Never part of `main` |
| `ed8c29a` | `4d8b682` |
| `f17cc2c` | `b7cb7ba` |
| `f9d17d2` | `d6342c6` |
| `fd77894` | `043ad88` |
| `fda9c0b` | `91bd2e7` |

Three files differ in old commits:

- `models/world/no-map.pt` is the [republished file](../world/frontier/published.json) everywhere, with the same network. In commits before the republication, the test that compares
  its file digest with the lock therefore fails.
- `experiments/bench/probe_mlp.sh` no longer names a folder.
- `.claude/settings.local.json`, a local settings file that was tracked by mistake until October 2026, is gone.
