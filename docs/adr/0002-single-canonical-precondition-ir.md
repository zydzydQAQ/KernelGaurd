# Single Canonical Precondition IR Shared by SACE, Host Planner, and PTX Prologue

Status: accepted

SACE analysis directly produces one `CanonicalCheck` / `CanonicalPreconditionSet` representation consumed identically by host-side `RewrittenEntryPlan::prepare_launch_fast` (~30 ns dispatch) and device-side PTX prologue code generation. Eliminating the shadow `EntryPrecondition -> CanonicalCheck` copy removes 60+ duplicated fields and prevents host/device semantic drift across alignment, signed-32-bit overflow, and multi-factor `ProdND` bounds checks.
