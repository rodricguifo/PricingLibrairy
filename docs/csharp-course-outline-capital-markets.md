# Course outline and capital markets plan

Course: "C# 14 - Ultimate Guide - Beginner to Advanced | Master class" (Udemy, Harsha Vardhan)
Total: 40 sections, 489 lectures, 87h 38m

The "Trading Desk" column is the learner's own project, not part of the course.
Hours are course hours, calculated from the lecture durations and rounded.
Sections marked * are numbered from their position or the quiz titles; check them on Udemy.

## Phase 1 - Foundations (about 13 h)

| Section | Topics | Hours | Trading Desk step |
|---|---|---|---|
| 1 | .NET, CLI, CLR, C# overview, naming conventions | 1.5 | None (theory) |
| 2 | Console, variables, primitive types, operators, if, switch, loops | 3.0 | Calculate the value and P&L of one trade |
| 3 | Bank project: login and menus | 0.3 | Trading Desk main menu |
| 4 | Classes and objects | 0.7 | First `Trade` class |
| 5 | Fields, access modifiers, static, const, readonly | 1.2 | Trade ID counter, fee constants |
| 6 | Methods, encapsulation, parameters, overloading, recursion | 3.2 | `CalculateNotional()`, `CalculatePnL()` |
| 7 | Casting, Parse, TryParse, conversion | 0.8 | Safe entry of prices and quantities |
| 8 | Constructors, object initializers | 0.9 | Always create a valid `Trade` |
| 9 | Properties and indexers | 1.5 | Validated properties, `Position` by ticker |

## Phase 2 - Object-oriented design (about 10 h)

| Section | Topics | Hours | Trading Desk step |
|---|---|---|---|
| 10 | Inheritance, hiding, overriding, sealed | 1.6 | `Instrument` with `Equity` and `Bond` |
| 11 | Abstract classes, interfaces, polymorphism | 1.9 | `IPriceable`, abstract `Instrument`, `Option` |
| 12 | Namespaces | 0.7 | Organize Instruments, Trades, Risk |
| 13 | Partial and static classes, enums | 0.7 | `Side`, `Currency`, `OptionType` enums |
| 14 | Structures | 1.1 | `Money` and `Price` structs |
| 15 | System.Object, boxing, unboxing | 0.7 | Readable `ToString()` for trades |
| 16 | Generics | 0.8 | Generic `Repository<T>` |
| 17 | Nullable types, null operators | 0.6 | Missing market prices |
| 18 | Extension methods, var, dynamic, inner classes | 0.9 | `ToBasisPoints()` |
| 19 | Garbage collection, IDisposable, using | 0.9 | Clean closing of a price feed |

## Phase 3 - Delegates, collections and LINQ (about 19 h)

| Section | Topics | Hours | Trading Desk step |
|---|---|---|---|
| 20 | Delegates, events, lambdas, Func, Action, expression trees | 2.8 | Price alerts |
| 21 | Arrays, multi-dimensional, cloning | 2.5 | Price history, correlation matrix |
| 22-23* | List, Dictionary, HashSet, Queue, custom collections, IComparable, covariance | 9.9 | Portfolio and simple order book |
| 24* | Constructor chaining, private constructors, anonymous types | 1.1 | Controlled creation of instruments |
| 25* | Tuples, deconstruction, discards | 0.6 | Return bid and ask together |
| 26* | LINQ basics | 1.8 | P&L and exposure by instrument |

## Phase 4 - Data, files and application layers (about 18 h)

| Section | Topics | Hours | Trading Desk step |
|---|---|---|---|
| 27* | Strings, StringBuilder, DateTime, Math, regex, number systems, encoding | 6.1 | Maturities, settlement dates, ISIN format check |
| 28 | Files, streams, binary, JSON and XML serialization | 6.0 | Import and export trades |
| 29 | Exceptions, custom exceptions, logging | 3.9 | `InvalidTradeException`, error log |
| 30* | Bank project: entities, DAL, BLL, presentation layer | 2.3 | Rebuild Trading Desk in layers |

## Phase 5 - Modern C# and concurrency (about 23 h)

| Section | Topics | Hours | Trading Desk step |
|---|---|---|---|
| 31 | C# 9-10: nullable references, pattern matching, records | 9.3 | Immutable trades as records |
| 32 | Threads, locks, concurrent collections, semaphores | 8.6 | Protect positions updated by several threads |
| 33 | Tasks, cancellation, continuations | 3.7 | Value several portfolios in parallel |
| 34 | Async and await; course exercise: Stocks Simulator | 1.3 | Simulated live market data feed |

## Phase 6 - Recent C# and final tests (about 5 h)

| Section | Topics | Hours | Trading Desk step |
|---|---|---|---|
| 35 | C# 11: raw strings, list patterns, required members | 1.8 | Required fields on trades |
| 36 | C# 12: primary constructors, collection expressions | 0.8 | Simplify existing classes |
| 37* | C# 13: params collections, partial properties, field keyword | 0.9 | Targeted refactoring |
| 38* | C# 14: extension blocks, null-conditional assignment, Span | 1.3 | Fast parsing of price data |
| 39* | Final practice tests, levels 1 and 2 | - | Full project review |
| 40* | Bonus lecture | 0.1 | - |

## Suggested pace

About 150 hours in total, counting exercises and the Trading Desk project (an estimate).
At 7 hours per week, that is about 21 weeks:

| Phase | Weeks |
|---|---|
| 1 | 1-3 |
| 2 | 4-5 |
| 3 | 6-10 |
| 4 | 11-14 |
| 5 | 15-20 |
| 6 | 21 |

## Notes for the tutor

- Binary serialization (section 28): if the lecture uses `BinaryFormatter`, treat it as theory only. It is unsafe and no longer works by default since .NET 9. Use JSON in the project.
- `ArrayList` and `Hashtable` (sections 22-23): know them for interviews and old code. Use `List<T>` and `Dictionary<TKey, TValue>` in the project.
- C# 14 (section 38) needs the .NET 10 SDK.

## After the course

Not covered by the course: ADO.NET, Entity Framework, WPF, WCF, WinForms, cryptography, assemblies.

1. SQL Server with EF Core: store trades and positions
2. Unit testing
3. ASP.NET Core API
4. Azure deployment
5. Black-Scholes, Greeks, Value at Risk
