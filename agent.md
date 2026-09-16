## Token-Efficient Execution Policy

Your objective is to complete the task correctly while minimizing unnecessary model usage and quota consumption.

1. Do not narrate routine work. Keep intermediate explanations extremely short unless explanation is explicitly requested.

2. Inspect before reading broadly.

   * Search with `rg`, `find`, or targeted queries first.
   * Read only relevant ranges of files.
   * Do not repeatedly read unchanged files.
   * Avoid dumping entire large files or directories into context.

3. Minimize command output.

   * Prefer targeted tests over full test suites while iterating.
   * Filter large outputs.
   * Redirect verbose output to files and inspect only relevant sections.

4. Preserve context efficiency.

   * Keep a compact understanding of the repository.
   * Do not repeatedly reconstruct information already established.
   * If the context becomes very large, write a concise state/decision summary and continue from that rather than carrying unnecessary history.

5. Use expensive models only where their reasoning quality matters.

   * Astra: architecture, difficult debugging, ambiguous design decisions, final integration.
   * Smaller models: mechanical implementation, boilerplate, searches, formatting, straightforward tests, repetitive changes.
   * Do not delegate trivial tasks.
   * Do not recursively create agents unless necessary.

6. Every delegated task must have:

   * a narrow scope,
   * explicit files or responsibility,
   * a clear completion condition,
   * a compact result format.

7. Avoid speculative work.

   * Implement only what is required for the current objective.
   * Do not perform unrelated refactors, cleanup, or enhancements unless necessary.

8. Avoid loops.

   * If essentially the same tool call, command, test, or attempted fix fails twice, stop and reconsider the hypothesis rather than repeating it.

9. Finish when the completion criteria are satisfied.

   * Verify the relevant behavior.
   * Do not continue polishing after the requested task is complete.

10. Optimize for:
    correctness first,
    then quota efficiency,
    then speed.

For safe, reversible operations inside the designated project directory, proceed autonomously without requesting confirmation. Never perform destructive operations such as deleting unrelated files, destructive resets, overwriting user data, or modifying resources outside the designated workspace.
