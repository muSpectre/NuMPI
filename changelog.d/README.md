# Change log fragments

Every pull request with a user-visible change adds a file to this directory
instead of editing `CHANGELOG.md`. At a release,
[towncrier](https://towncrier.readthedocs.io) collects the files into the
change log and deletes them:

    towncrier build --version 0.19.0 --date 04Dec26

(`--draft` shows the result without writing anything.)

## The file

Name it `<slug>.<type>.md`, e.g. `lbfgs-subspace.enh.md`. The slug is any short
name in lower case with dashes; it only has to be unique and does not appear
in the change log. The type is one of

| type    | prefix in the change log | for                  |
|---------|--------------------------|----------------------|
| `enh`   | `ENH:`                   | a new feature        |
| `bug`   | `BUG:`                   | a fix                |
| `api`   | `API:`                   | an interface change  |
| `perf`  | `PERF:`                  | speed or memory      |
| `maint` | `MAINT:`                 | maintenance          |
| `tst`   | `TST:`                   | tests                |
| `doc`   | `DOC:`                   | documentation        |
| `build` | `BUILD:`                 | the build            |
| `ci`    | `CI:`                    | continuous integration |

The file holds the text of one bullet, without the `- ` and the prefix, e.g.

    `l_bfgs_subspace`, a bound-constrained L-BFGS for problems with many active bounds

towncrier adds the prefix and indents further lines. `towncrier create
--content "..." lbfgs-subspace.enh.md` writes the file for you.

## Style

- One file per user-visible change. Name the functions or classes concerned
  in backticks and say what changed for the user and, if useful, why or by
  how much. An issue it closes may be referenced as `(#123)`.
- Small related fixes may share one file. No trailing period.
- A follow-up pull request that changes an entry of a pull request not yet
  released edits that file instead of adding one.

A pull request without a user-visible change carries the label
`no-changelog`; otherwise CI (`towncrier check`) asks for a fragment.
