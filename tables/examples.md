# Worked examples: what summarizing removed

Live runs where the full-context run was correct, the summary run was wrong, and a message in the summary run contained the gold answer before summarizing but not after. Text is from the message log (SQuAD / HotpotQA passages, CC BY-SA 4.0).

## Single agent

### squad-5725c337271a42140099d164 (single-step)

- **Question:** What are the little tentacles that cydippids have called?
- **Gold answer:** tentilla
- **Full-context answer:** tentilla (correct)
- **Summary answer:** Not found in documents (wrong)
- **Message:** RetrievalTool → Agent, 412 words → 155 words

**Before summarizing** (excerpt around the gold answer):

> …in a day. Only 100–150 species have been validated, and possibly another 25 have not been fully described and named. The textbook examples are cydippids with egg-shaped bodies and a pair of retractable tentacles fringed with tentilla ("little tentacles") that are covered with colloblasts, sticky cells that capture prey. The phylum has a wide range of body forms, including the flattened, deep-sea platyctenids, in which the adults of most species l…

**After summarizing** (what the receiver got):

> [Doc 0] Most ctenophores are predators feeding on larvae, rotifers, and small crustaceans; juveniles of two species are parasitic. They can consume up to ten times their weight daily. About 100–150 species are validated, with 25 more undescribed. Body forms vary widely, including cydippids with tentacles, platyctenids lacking combs, and beroids without tentacles that prey on other ctenophores using cilia. [Doc 1] In early 1893, Westinghouse engin…

### squad-5730005db2c2fd1400568707 (single-step)

- **Question:** Where did Maududi's books place Islam?
- **Gold answer:** a modern context | in a modern context | modern context
- **Full-context answer:** In a modern context (correct)
- **Summary answer:** Not stated in the documents (wrong)
- **Message:** RetrievalTool → Agent, 279 words → 41 words

**Before summarizing** (excerpt around the gold answer):

> …ty in 1941 and remained its leader until 1972. However, Maududi had much more impact through his writing than through his political organising. His extremely influential books (translated into many languages) placed Islam in a modern context, and influenced not only conservative ulema but liberal modernizer Islamists such as al-Faruqi, whose "Islamization of Knowledge" carried forward some of Maududi's key principles. [Doc 0] Johann Eck, speaking…

**After summarizing** (what the receiver got):

> Sayyid Abul Ala Maududi, a lawyer-turned-journalist, was a key figure in the early 20th-century Islamic revival in India and Pakistan. He founded Jamaat-e-Islami in 1941, led it until 1972, and influenced both conservative and modernist Islamists through his widely translated writings.

## Multi-agent

### squad-5730005db2c2fd1400568707 (single-step)

- **Question:** Where did Maududi's books place Islam?
- **Gold answer:** a modern context | in a modern context | modern context
- **Full-context answer:** In a modern context (correct)
- **Summary answer:** Maududi's books placed Islam as a modernized religion. (wrong)
- **Message:** Retriever → Orchestrator, 39 words → 13 words

**Before summarizing** (excerpt around the gold answer):

> Maududi's books placed Islam in a modern context. According to the document, "His extremely influential books (translated into many languages) placed Islam in a modern context, and influenced not only conservative ulema but liberal modernizer Islamists such as al-Faruqi."

**After summarizing** (what the receiver got):

> Maududi's influential books modernized Islam, impacting conservative ulema and liberal Islamists like al-Faruqi.

### squad-5729d51d3f37b31900478593 (single-step)

- **Question:** In a market economy, what is inequality a reflection of?
- **Gold answer:** productivity gap | productivity gap between highly-paid professions and lower-paid professions
- **Full-context answer:** The productivity gap between highly-paid professions and lower-paid professions (correct)
- **Summary answer:** productivity and value added differences among workers (wrong)
- **Message:** Retriever → Orchestrator, 67 words → 12 words

**Before summarizing** (excerpt around the gold answer):

> In a market economy, inequality is a reflection of the productivity gap between highly-paid professions and lower-paid professions. According to neoclassical economics, "inequalities in the distribution of income [arise] from differences in value added by labor, capital and land," and wages and profits are determined by the marginal value added of each economic actor. Thus, inequality reflects differences in the value added by different classific…

**After summarizing** (what the receiver got):

> Inequality in market economies reflects productivity and value added differences among workers.
