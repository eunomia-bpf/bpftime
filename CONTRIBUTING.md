# Contributing to bpftime

The bpftime team encourages community feedback and contributions.
Thank you for your interest in making bpftime better! There are several
ways you can get involved.

If you are looking for a good way to contribute to the project, please:

* have a look at the [available issue templates](https://github.com/eunomia-bpf/bpftime/issues/new/choose)
and checkout the [examples of good first issues](https://github.com/eunomia-bpf/bpftime/contribute)
(or [click here](https://github.com/eunomia-bpf/bpftime/labels/good%20first%20issue)).

* look through the [issues that need help](https://github.com/eunomia-bpf/bpftime/labels/help%20wanted).

## Reporting issues and suggesting new features

For code or documentation changes, open a pull request directly. An issue is not
a prerequisite. Use the pull request description for the problem, design,
validation and any open design questions; link existing discussions when useful.

If you find that the project is not working properly, please file a report using
the [Bug Report template](https://github.com/eunomia-bpf/bpftime/issues/new?assignees=&labels=bug&template=bug_report.md&title=[BUG]).
Should the template provided not suit your needs, feel free to make a
[Custom Issue Report](https://github.com/eunomia-bpf/bpftime/issues/new?assignees=&labels=&projects=&template=custom.md&title=),
but please label it accordingly.

We are happy to hear your ideas for how to further improve bpftime,
ensuring it suits your needs. Check the [Issues](https://github.com/eunomia-bpf/bpftime/issues)
and see if others have submitted similar feedback. You can upvote existing feedback
(using the thumbs up reaction/by commenting) or [submit a new suggestion](https://github.com/eunomia-bpf/bpftime/labels/feature).

We always look at upvoted items in [Issues](https://github.com/eunomia-bpf/bpftime/issues)
when we decide what to work on next. We read the comments and we look forward to
hearing your input.

## Finding issues you can help with

Looking for something to work on?
Issues marked [`good first issue`](https://github.com/eunomia-bpf/bpftime/labels/good%20first%20issue)
are a good place to start.

You can also check the [`help wanted`](https://github.com/eunomia-bpf/bpftime/labels/help%20wanted)
tag to find other issues to help with. If you're interested in working on a fix,
leave a comment to let everyone know and to help avoid duplicated effort from others.

## Contributions we accept

We highly appreciate any contributions that help us improve the end product, with
a high emphasis being put on any bug fixes you can manage to create and direct
improvements which address the top issues reported by bpftime users. Some general
guidelines:

### DOs

* **DO** keep each pull request focused on one root cause or cohesive capability
(splitting broad changes into separate atomic pull requests when needed). Use the
Pull Request Template; link a related issue or discussion if one exists.

* **DO** follow our [Coding and Style](#style-guidelines) guidelines, and keep code
changes as small as possible.

* **DO** read [.github/DECISIONS.md](.github/DECISIONS.md) before starting a change. It records
the design questions the maintainers have settled; a pull request that reverses
one of them needs a new maintainer decision first.

* **DO** put new files and directories under an existing top-level
directory. Do not add files or directories at the top level of the
repository, and do not change the top-level `README.md`.

* **DO** include corresponding tests whenever possible.

* **DO** include a benchmark and a performance impact analysis in every pull
request: master vs. your change on the same machine, plus which hot paths the
change touches and what it adds or removes there. The Pull Request Template has
a section for it.

* **DO** check for additional occurrences of the same problem in other parts of the
codebase before submitting your PR.

* **DO** write a good description for your pull request. More detail is better.
Describe *why* the change is being made and *why* you have chosen a particular solution.
Describe any manual testing you performed to validate your change.

### DO NOTs

* **DO NOT** bundle orthogonal changes into one PR (**one PR, one thing**). Keep a change together with its own tests and documentation, and never combine unrelated changes with `and` (such as distinct bug fixes, refactors, dependency updates, or unrelated CI changes); split independent work into separate atomic PRs against `master`.

> Submitting a pull request is not a guarantee it will be approved.
> The change must meet our high bar for code quality, architecture and performance.

## Making changes to the code

### Preparing your development environment

To learn how to build the code and run tests, follow the instructions in the [README](README.md).

### Style guidelines

The code in this project uses several different coding styles, depending on the
age and history of the code. Please attempt to match the style of surrounding
code as much as possible. In new components, prefer the patterns described in the
[C++ core guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines).

### Testing

Your change should include tests to verify new functionality wherever possible.
Code should be structured so that it can be unit tested independently of the UI.
Manual test cases should be used where automated testing is not feasible.

### Git workflow

The core principle of the project, when it comes to Git workflows is that the
`master` branch should always be in a healthy state which is ready for release.
Every commit on master should be deployable on push. To ensure this, pull request
**must not** be made directly on master. **Each change** should either be made in
the **development branch** (named a variation of development, i.e. `dev`) or in a
separate branch, named as a short summary of the change.

If your change is complex, please clean up the branch history before submitting a
pull request. You can use [git rebase](https://git-scm.com/book/en/v2/Git-Branching-Rebasing)
to group your changes into a small number of commits which we can review one at a
time.

When completing a pull request, we will generally squash your changes into a single
commit. After confirming that the change works as intended, the branch *might* be
deleted, in order to prevent branch polluting. Please let us know if your pull request
needs to be merged as separate commits.

### Continuous Integration

For this project, CI is provided by [GitHub Actions](https://github.com/features/actions),
with workflows found in the [`.github/workflows` folder](.github/workflows). Workflows
are run automatically on every commit made on the master branch, unless told to skip
for that particular commit.

To skip CI runs on a particular commit, include either `[skip ci]` or `[ci skip]`
in the commit message.

```bash
# an example of a commit message that would not trigger CI workflows
git commit -m "my normal commit message [skip ci]"
# or
git commit -m "my normal commit message [ci skip]"
```

## Review process

After submitting a pull request, members of the team will review your code. We will
assign the request to an appropriate reviewer (if applicable). Any member of the
community may participate in the review, but at least one member of the project team
will ultimately approve the request.

Often, multiple iterations or discussions will be needed to responding to feedback
from reviewers. Try looking at [past pull requests](https://github.com/eunomia-bpf/bpftime/pulls?q=is%3Apr+is%3Aclosed)
to see what the experience might be like.
