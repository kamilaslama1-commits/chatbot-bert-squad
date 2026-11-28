import os

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import BertTokenizerFast

# ===============================================================
# 1. Chargement du dataset SQuAD (splits train et validation)
# ===============================================================
dataset = load_dataset("rajpurkar/squad")

print("Dataset structure:", dataset)
print("Number of training examples:", len(dataset["train"]))
print("Number of validation examples:", len(dataset["validation"]))

# Inspection d'un exemple précis
example = dataset["train"][0]
print("\n--- Example 0 ---")
print("ID:", example["id"])
print("Title:", example["title"])
print("Context:", example["context"])
print("Question:", example["question"])
print("Answers:", example["answers"])

# ===============================================================
# 2. Analyse exploratoire des données (EDA)
# ===============================================================
df_train = pd.DataFrame(dataset["train"])

# Calcul du nombre de mots pour le contexte, la question et la réponse
df_train["context_len"] = df_train["context"].apply(lambda x: len(x.split()))
df_train["question_len"] = df_train["question"].apply(lambda x: len(x.split()))
df_train["answer_len"] = df_train["answers"].apply(lambda x: len(x["text"][0].split()))

# Statistiques descriptives
print("\n--- Length statistics (in words) ---")
print(df_train[["context_len", "question_len", "answer_len"]].describe())

# Vérification des questions sans réponse
empty_answers = df_train[df_train["answers"].apply(lambda x: len(x["text"]) == 0)]
print("\nNumber of unanswerable questions:", len(empty_answers))

# Visualisation et sauvegarde des graphiques
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

sns.histplot(df_train["context_len"], bins=40, ax=axes[0], color="skyblue")
axes[0].set_title("Context Length (words)")

sns.histplot(df_train["question_len"], bins=25, ax=axes[1], color="salmon")
axes[1].set_title("Question Length (words)")

sns.histplot(df_train["answer_len"], bins=25, ax=axes[2], color="lightgreen")
axes[2].set_title("Answer Length (words)")

plt.tight_layout()
plt.savefig("eda_squad_distributions.png")
print("\nPlot saved as: eda_squad_distributions.png")

# ===============================================================
# 3. Tokenization et préparation des données pour BERT
# ===============================================================
model_name = "bert-base-uncased"
tokenizer = BertTokenizerFast.from_pretrained(model_name)

max_length = 384  # Longueur maximale de la séquence (question + contexte)
doc_stride = 128  # Chevauchement entre fenêtres si le contexte est trop long


def prepare_train_features(examples):
    # Nettoyage des espaces superflus dans les questions
    questions = [q.strip() for q in examples["question"]]

    # Tokenisation conjointe (question, contexte) avec fenêtres glissantes si nécessaire
    tokenized_examples = tokenizer(
        questions,
        examples["context"],
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    # Association de chaque fenêtre à l'exemple d'origine
    if "overflow_to_sample_mapping" in tokenized_examples:
        sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")
    elif "overflow_to_mapping" in tokenized_examples:
        sample_mapping = tokenized_examples.pop("overflow_to_mapping")
    else:
        sample_mapping = list(range(len(tokenized_examples["input_ids"])))

    offset_mapping = tokenized_examples.pop("offset_mapping")

    start_positions = []
    end_positions = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized_examples["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)

        # sequence_ids identifie la question (0), le contexte (1) ou les tokens spéciaux/padding (None)
        sequence_ids = tokenized_examples.sequence_ids(i)

        sample_index = sample_mapping[i]
        answers = examples["answers"][sample_index]

        # Si aucune réponse n'est présente, on pointe sur [CLS]
        if len(answers["answer_start"]) == 0:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
        else:
            start_char = answers["answer_start"][0]
            end_char = start_char + len(answers["text"][0])

            # Début et fin du contexte dans la séquence de tokens
            token_start_index = 0
            while sequence_ids[token_start_index] != 1:
                token_start_index += 1

            token_end_index = len(input_ids) - 1
            while sequence_ids[token_end_index] != 1:
                token_end_index -= 1

            # Vérifie si la réponse est entièrement contenue dans cette fenêtre
            if not (offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char):
                start_positions.append(cls_index)
                end_positions.append(cls_index)
            else:
                while token_start_index < len(offsets) and offsets[token_start_index][0] <= start_char:
                    token_start_index += 1
                start_positions.append(token_start_index - 1)

                while offsets[token_end_index][1] >= end_char:
                    token_end_index -= 1
                end_positions.append(token_end_index + 1)

    tokenized_examples["start_positions"] = start_positions
    tokenized_examples["end_positions"] = end_positions
    return tokenized_examples


# Test rapide sur 1 000 exemples d'entraînement
small_train = dataset["train"].select(range(1000))
processed_train = small_train.map(
    prepare_train_features,
    batched=True,
    remove_columns=small_train.column_names,
)

print("\n--- Dataset ready for BERT ---")
print(processed_train)
print("First 5 start_positions:", processed_train["start_positions"][:5])
print("First 5 end_positions  :", processed_train["end_positions"][:5])