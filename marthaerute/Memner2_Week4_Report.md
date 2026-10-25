 Individual Report – Week 4

Design and Implementation of a Gaussian Naive Bayes Classifier from Scratch in C++

| | |
|---|---|
| **Name** |AMUJO MARTHA ERUTE |
| **Registration number** |25/U/08685/PS |
| **Group** | 17 – Gaussian Naive Bayes in C++ |
| **Member number** | 2 |
| **Role** | Saving a trained model (`GaussianNB::save`) |
| **Branch** | feature/gnb-save |
| **Week** | 4 |

## 1. Objective

Write the part of the program that saves a trained `GaussianNB` model to a text file, so that the model can be loaded again later without training it a second time. Member 3 writes the matching `GaussianNB::load`, so the file format has to be clear and exact.

## 2. What I implemented

| Item | Description |
|---|---|
| `src/gnb_save.cpp` | The implementation of `GaussianNB::save(path)`. |
| `tests/test_save.cpp` | Unit test for `save`. |

The file format is documented in a comment at the top of `src/gnb_save.cpp`:

```
GNB-MODEL 1
classes <K> features <D>
epsilon <e> relative <0|1> effective <e2>
counts <K integers>
priors <K numbers>
means                 (followed by K lines of D numbers)
variances             (followed by K lines of D numbers)
```

## 3. How it works

The function first checks that the model has been fitted. If it has not, there is nothing to save, so it throws `std::logic_error` and no file is created. Then it opens the file for writing. If the file cannot be opened, for example because the folder does not exist, it throws `std::runtime_error` with a message that includes the path.

The first line of the file is the name and version of the format (`GNB-MODEL 1`), so that `load` can refuse a file it does not understand. The next lines store the number of classes and features, the smoothing settings, the class counts and the priors. After that come the means and variances, one line per class with one number per feature.

All numbers are written with 17 significant digits (`std::setprecision(17)`). This is enough for a `double` to be read back as exactly the same value, which the round-trip test in Week 4 needs. After writing, the function checks the stream again and throws `std::runtime_error` if the write failed. `save` is `const`, so it does not change the model.

## 4. Testing and results

The test uses a small model that can be checked by hand: two classes and one feature, with values 1 and 3 for class 0 and 10 and 14 for class 1.

| Check | Expected / result | Status |
|---|---|---|
| Saving an unfitted model | Throws `std::logic_error` and creates no file | Written, CI pending |
| First line of the file | `GNB-MODEL 1` | Written, CI pending |
| Second line of the file | `classes 2 features 1` | Written, CI pending |
| Counts and priors lines | `counts 2 2` and `priors 0.5 0.5` | Written, CI pending |
| Class means in the file | 2 and 12 (checked by hand: (1+3)/2 and (10+14)/2) | Written, CI pending |
| `variances` section present | Yes | Written, CI pending |
| Saving to a folder that does not exist | Throws `std::runtime_error` | Written, CI pending |
| Model unchanged after saving | Still fitted, mean of class 1 is still 12 | Written, CI pending |

I could not run the tests on my own computer because my local `gaussian_nb.h` was older than the version on `main`. The build and tests will be checked by the CI run on the pull request.

## 5. Files submitted and Git record

- `src/gnb_save.cpp`
- `tests/test_save.cpp`

| Item | Answer |
|---|---|
| Branch created from latest main | Yes |
| Only my own files were changed (checked with `git status`) | Yes |
| Tests passed before pushing | Not run locally; CI check pending |
| Pull request link | https://github.com/Peter-Gowri/group17-gnb-classifier/pull/38 |
| Reviewed and merged by | |

## 6. Challenges I faced and how I solved them

- **Wrong branch.** I was still on my Week 3 branch (`feature/gnb-training`), which had changes that were not part of this task. I created a new branch from the latest `main` before committing, so only my two files went into the pull request.
- **Files that must not be pushed.** `git status` showed an untracked `backup/` folder and some files from earlier work. I added my two files by name instead of using `git add .`, and checked `git status` again before committing.
- **Typing mistake in a git command.** I typed `git chekout` and got "not a git command". Reading the message and correcting the spelling fixed it.
- **Red squiggle and errors in VS Code.** The editor underlined `save` and showed 15 problems. This was most likely because my local `gaussian_nb.h` was older than the version on `main`, which declares `save`. Since the CI run builds the code on `main`, I pushed and waited for its result.

## 7. What I learned

- A saved model must be written in a fixed, documented format, because another member's `load` has to read it back exactly.
- Writing `double` values with 17 digits keeps them exact when they are read back.
- Throwing `std::logic_error` for a wrong use of the function and `std::runtime_error` for a file problem tells the caller what went wrong.
- Git: checking `git status` before every commit, adding files by name, and keeping unrelated work out of a pull request.

## 8. Plan for Week 5

Check the result of the CI run on pull request #38 and fix anything that fails. Answer review comments if there are any. Help with the round-trip test once `load` is merged.

## 9. AI use declaration

**Tool used:** Claude (Anthropic).

**How I used it:**
- To review my `gnb_save.cpp` and `test_save.cpp`. It checked the logic and the hand-calculated test values, and suggested adding `#include <string>` and checking the variance values in the test.
- To explain the git steps (creating a branch, adding only my files, committing, pushing and opening a pull request) and to help me read terminal output.
- To draft this report in the same layout as the example report.

**What I did myself:** I ran all the git commands, pushed the branch and opened pull request #38. I am responsible for the final content of the code and of this report.

## 10. References

1. cppreference.com. *std::basic_ofstream*. https://en.cppreference.com/w/cpp/io/basic_ofstream
2. cppreference.com. *std::setprecision*. https://en.cppreference.com/w/cpp/io/manip/setprecision
3. cppreference.com. *Exception handling: std::logic_error and std::runtime_error*. https://en.cppreference.com/w/cpp/error
4. Chacon, S. and Straub, B. *Pro Git* (2nd ed.). https://git-scm.com/book
5. GitHub Docs. *About pull requests*. https://docs.github.com/en/pull-requests

Name: __AMUJO MARTHA ERUTE____________________    Reg. No.: ____25/U/08685/PS________ 
