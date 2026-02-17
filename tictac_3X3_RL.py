import random
import numpy as np
from collections import defaultdict

# Create an empty board
def new_board():
    return [" "] * 9

# Print board (for debugging later)
def print_board(board):
    for i in range(0, 9, 3):
        print(board[i:i+3])
    print()

# create board as tuple for AI
def get_state(board):
    return tuple(board)

# get available actions
def available_moves(board):
    return [i for i, spot in enumerate(board) if spot == " "]

# check winner
def check_winner(board):
    winning_positions = [
        [0,1,2], [3,4,5], [6,7,8],  # rows
        [0,3,6], [1,4,7], [2,5,8],  # cols
        [0,4,8], [2,4,6]            # diagonals
    ]
    
    for pos in winning_positions:
        a, b, c = pos
        if board[a] == board[b] == board[c] and board[a] != " ":
            return board[a]
    
    if " " not in board:
        return "Draw"
    
    return None

# create Q-table for AI
Q = defaultdict(lambda: np.zeros(9))

epsilon = 0.2  # exploration rate

# choose action using epsilon-greedy strategy
def choose_action(state, board):
    moves = available_moves(board)
    
    if random.uniform(0, 1) < epsilon:
        return random.choice(moves)  # explore
    
    q_values = Q[state]
    # Only consider available moves
    q_available = [(i, q_values[i]) for i in moves]
    max_q = max(q_available, key=lambda x: x[1])[1]
    best_moves = [i for i, q in q_available if q == max_q]
    
    return random.choice(best_moves)

alpha = 0.1
gamma = 0.9

# update Q-table based on reward
def update_q(state, action, reward, next_state):
    max_future_q = np.max(Q[next_state])
    Q[state][action] += alpha * (reward + gamma * max_future_q - Q[state][action])


# play game
def play_game():
    board = new_board()
    state = get_state(board)
    current_player = "X"
    history = []
    
    while True:
        action = choose_action(state, board)
        board[action] = current_player
        
        next_state = get_state(board)
        winner = check_winner(board)
        
        history.append((state, action, current_player))
        
        if winner is not None:
            # Assign rewards
            for s, a, player in history:
                if winner == "Draw":
                    reward = 0
                elif winner == player:
                    reward = 1
                else:
                    reward = -1
                
                update_q(s, a, reward, next_state)
            break
        
        state = next_state
        current_player = "O" if current_player == "X" else "X"\
        
epsilon = 0

# play game without learning to see how the AI performs after training
def play_game_no_learning():
    board = new_board()
    state = get_state(board)
    current_player = "X"
    
    while True:
        action = choose_action(state, board)
        board[action] = current_player
        
        winner = check_winner(board)
        if winner is not None:
            return winner
        
        state = get_state(board)
        current_player = "O" if current_player == "X" else "X"

        
# Train the AI
for i in range(50000):
    play_game()

# Test the AI
results = {"X": 0, "O": 0, "Draw": 0}

for _ in range(1000):
    winner = play_game_no_learning()
    results[winner] += 1

print(results)
print(len(Q))


