import numpy as np
import pickle
from tensorflow.keras.utils import to_categorical
from model.lstm_model import build_model

def prepare_sequences(notes, sequence_length=100):
    pitchnames = sorted(set(notes))
    note_to_int = {note: num for num, note in enumerate(pitchnames)}

    input_seq, output_seq = [], []
    for i in range(len(notes) - sequence_length):
        seq_in = notes[i:i + sequence_length]
        seq_out = notes[i + sequence_length]
        input_seq.append([note_to_int[n] for n in seq_in])
        output_seq.append(note_to_int[seq_out])

    n_patterns = len(input_seq)
    X = np.reshape(input_seq, (n_patterns, sequence_length, 1)) / float(len(pitchnames))
    y = to_categorical(output_seq, num_classes=len(pitchnames))

    return X, y, note_to_int, pitchnames

def train_model(notes):
    X, y, note_to_int, pitchnames = prepare_sequences(notes)
    model = build_model((X.shape[1], X.shape[2]), len(pitchnames))
    model.fit(X, y, epochs=50, batch_size=64)

    # Save model and mappings
    model.save("music_model.h5")
    with open("note_mappings.pkl", "wb") as f:
        pickle.dump((note_to_int, pitchnames), f)

