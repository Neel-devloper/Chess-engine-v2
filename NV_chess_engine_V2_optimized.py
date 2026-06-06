import chess
import static_eval
import time

class NV_chess_engine_V2:
    """
    Highly optimized chess engine with advanced minimax search.
    
    Optimizations implemented:
    1. Alpha-Beta Pruning: Dramatically reduces search space by eliminating bad branches
    2. Transposition Table (TT): Cache positions to avoid re-evaluation
    3. Principal Variation Search (PVS): Uses null-window searches for better move ordering
    4. Iterative Deepening: Gradually increases depth for better time management
    5. Move Ordering: TT move first, MVV-LVA captures, killer moves, history heuristic
    6. Quiescence Search: Extends search through captures to avoid horizon effect
    7. Killer Moves Heuristic: Per-ply killer moves for better cutoffs
    8. History Heuristic: Tracks successful moves from previous searches
    9. Null Move Pruning: Skip a turn to quickly prove positions are good/bad
    10. Late Move Reductions (LMR): Search promising moves deeply, others shallow
    11. Aspiration Windows: Use narrower alpha-beta windows for better pruning
    
    These optimizations allow the engine to search to greater depths in less time.
    """
    
    # Transposition table entry flags
    EXACT = 0
    LOWERBOUND = 1
    UPPERBOUND = 2
    
    def __init__(self, board):
        self.board = board
        self.transposition_table = {}  # TT: stores {zobrist_hash: (depth, score, flag, best_move)}
        self.nodes_searched = 0
        self.tt_hits = 0
        self.search_start_time = None
        self.killer_moves = [[None, None] for _ in range(100)]  # Per-ply killers (depth limit)
        self.history_table = {}  # History heuristic: track successful moves
        self.max_tt_size = 1000000  # Limit TT size to prevent memory issues
        
    def minimax(self, depth, ply, is_maximizing_player, alpha=float('-inf'), beta=float('inf'), do_null=True):
        """
        Enhanced minimax with all optimizations.
        
        Args:
            depth: Remaining search depth
            ply: Current ply (distance from root)
            is_maximizing_player: Whether we're maximizing or minimizing
            alpha, beta: Alpha-beta pruning bounds
            do_null: Whether null move pruning is allowed
        """
        self.nodes_searched += 1
        alpha_orig = alpha
        
        # Check transposition table first
        board_hash = self._get_board_hash()
        tt_entry = self.transposition_table.get(board_hash)
        tt_move = None
        
        if tt_entry and tt_entry['depth'] >= depth:
            self.tt_hits += 1
            score = tt_entry['score']
            flag = tt_entry['flag']
            tt_move = tt_entry['move']
            
            if flag == self.EXACT:
                return score
            elif flag == self.LOWERBOUND:
                alpha = max(alpha, score)
            elif flag == self.UPPERBOUND:
                beta = min(beta, score)
            
            if alpha >= beta:
                return score
        
        # Terminal conditions
        if depth == 0:
            return self._quiescence(ply, alpha, beta)
        
        if self.board.is_checkmate():
            # Mate scores should prefer shorter mates
            return (-99999 + ply) if is_maximizing_player else (99999 - ply)
        if self.board.is_stalemate() or self.board.is_insufficient_material():
            return 0
        
        # Null Move Pruning: skip a turn to quickly prove position is good
        # Don't use in endgame, check, or when last move was null
        if (do_null and depth >= 3 and not self.board.is_check() and 
            self._is_not_endgame()):
            
            self.board.push(chess.Move.null())
            # Search with reduced depth (R=2)
            null_score = -self.minimax(depth - 3, ply + 1, not is_maximizing_player, 
                                      -beta, -beta + 1, do_null=False)
            self.board.pop()
            
            # If null move causes beta cutoff, position is too good
            if null_score >= beta:
                return beta
        
        # Generate and order moves
        moves = self._order_moves(list(self.board.legal_moves), ply, tt_move)
        
        if not moves:
            return self.evaluate_board()
        
        best_move = None
        best_score = float('-inf') if is_maximizing_player else float('inf')
        move_count = 0
        
        for move in moves:
            move_count += 1
            self.board.push(move)
            
            # Determine reduction for Late Move Reductions (LMR)
            reduction = 0
            if (move_count > 4 and depth >= 3 and 
                not self.board.is_check() and 
                not self.board.is_capture(move) and
                not move.promotion):
                # Reduce search depth for later, quiet moves
                reduction = 1
                if move_count > 8:
                    reduction = 2
            
            # PVS with LMR
            if move_count == 1:
                # First move gets full window
                score = -self.minimax(depth - 1, ply + 1, not is_maximizing_player, 
                                     -beta, -alpha, do_null=True)
            else:
                # Null window search with reduction
                score = -self.minimax(depth - 1 - reduction, ply + 1, not is_maximizing_player,
                                     -alpha - 1, -alpha, do_null=True)
                
                # Re-search if score is within window
                if alpha < score < beta:
                    # Re-search with full depth and full window
                    score = -self.minimax(depth - 1, ply + 1, not is_maximizing_player,
                                         -beta, -alpha, do_null=True)
            
            self.board.pop()
            
            # Update best score
            if is_maximizing_player:
                if score > best_score:
                    best_score = score
                    best_move = move
                alpha = max(alpha, score)
            else:
                if score < best_score:
                    best_score = score
                    best_move = move
                beta = min(beta, score)
            
            # Alpha-beta cutoff
            if beta <= alpha:
                # Update killer moves and history
                if not self.board.is_capture(move):
                    self._update_killer(move, ply)
                    self._update_history(move, depth)
                break
        
        # Store in transposition table
        if best_move:
            flag = self.EXACT
            if best_score <= alpha_orig:
                flag = self.UPPERBOUND
            elif best_score >= beta:
                flag = self.LOWERBOUND
            
            self._store_tt(board_hash, depth, best_score, flag, best_move)
        
        return best_score
    
    def _order_moves(self, moves, ply, tt_move=None):
        """Order moves to maximize alpha-beta pruning effectiveness."""
        def move_score(move):
            score = 0
            
            # Hash move (from TT) is searched first - most important!
            if tt_move and move == tt_move:
                score += 1000000
            
            # Captures (MVV-LVA: Most Valuable Victim - Least Valuable Attacker)
            elif self.board.is_capture(move):
                captured = self.board.piece_at(move.to_square)
                attacker = self.board.piece_at(move.from_square)
                if captured and attacker:
                    piece_values = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                                  chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
                    # Higher score for capturing valuable pieces with cheap pieces
                    score += 10000 + piece_values.get(captured.piece_type, 0) * 10
                    score -= piece_values.get(attacker.piece_type, 0)
            
            # Promotions are very valuable
            if move.promotion:
                score += 8000
            
            # Killer moves (per-ply)
            if ply < len(self.killer_moves) and move in self.killer_moves[ply]:
                score += 3000
            
            # History heuristic
            history_key = (move.from_square, move.to_square)
            score += self.history_table.get(history_key, 0)
            
            # Bonus for center control
            if move.to_square in [chess.E4, chess.E5, chess.D4, chess.D5]:
                score += 10
            
            return score
        
        return sorted(moves, key=move_score, reverse=True)
    
    def _quiescence(self, ply, alpha, beta):
        """
        Quiescence search: extend search through captures at leaf nodes.
        Prevents horizon effect by evaluating only quiet positions.
        """
        self.nodes_searched += 1
        
        # Stand pat (static evaluation)
        stand_pat = self.evaluate_board()
        
        if stand_pat >= beta:
            return beta
        
        # Delta pruning: if we're so far behind that even capturing a queen won't help
        if stand_pat < alpha - 900:
            return alpha
        
        alpha = max(alpha, stand_pat)
        
        # Only search captures and promotions
        moves = []
        for move in self.board.legal_moves:
            if self.board.is_capture(move) or move.promotion:
                moves.append(move)
        
        # Order captures by MVV-LVA
        moves = self._order_moves(moves, ply)
        
        for move in moves:
            self.board.push(move)
            score = -self._quiescence(ply + 1, -beta, -alpha)
            self.board.pop()
            
            alpha = max(alpha, score)
            if alpha >= beta:
                return beta
        
        return alpha
    
    def _update_killer(self, move, ply):
        """Update per-ply killer moves when a beta cutoff occurs."""
        if ply < len(self.killer_moves):
            if move not in self.killer_moves[ply]:
                # Shift killers: move to position 0, shift 0 to 1
                self.killer_moves[ply][1] = self.killer_moves[ply][0]
                self.killer_moves[ply][0] = move
    
    def _update_history(self, move, depth):
        """Update history heuristic when a move causes a beta cutoff."""
        history_key = (move.from_square, move.to_square)
        bonus = depth * depth  # Deeper cutoffs are more valuable
        self.history_table[history_key] = self.history_table.get(history_key, 0) + bonus
        
        # Limit history scores to prevent overflow
        if self.history_table[history_key] > 100000:
            self.history_table[history_key] = 100000
    
    def _get_board_hash(self):
        """Generate a unique hash for the current board position using Zobrist hashing."""
        # Python-chess already has efficient hashing built in
        return chess.polyglot.zobrist_hash(self.board)
    
    def _store_tt(self, board_hash, depth, score, flag, move):
        """Store position in transposition table."""
        # Only store if deeper or same depth
        if board_hash in self.transposition_table:
            if self.transposition_table[board_hash]['depth'] > depth:
                return
        
        self.transposition_table[board_hash] = {
            'depth': depth,
            'score': score,
            'flag': flag,
            'move': move
        }
        
        # Clear old entries if TT gets too large
        if len(self.transposition_table) > self.max_tt_size:
            # Remove 10% of entries (oldest ones)
            keys_to_remove = list(self.transposition_table.keys())[:self.max_tt_size // 10]
            for key in keys_to_remove:
                del self.transposition_table[key]
    
    def _is_not_endgame(self):
        """Check if we're not in endgame (for null move pruning)."""
        # Simple heuristic: if we have queens or multiple pieces, not endgame
        piece_count = len(self.board.piece_map())
        has_queen = bool(self.board.pieces(chess.QUEEN, self.board.turn))
        return piece_count > 10 or has_queen
    
    def evaluate_board(self, player_color=chess.BLACK):
        """Evaluate the board position from the given player's perspective."""
        score = static_eval.evaluate_board(self.board)
        # Negate if we're evaluating from black's perspective
        if player_color == chess.BLACK:
            return -score
        return score
    
    def get_best_move(self, max_depth, player_color=chess.BLACK, time_limit=None):
        """
        Get the best move using iterative deepening with aspiration windows.
        
        Args:
            max_depth: Maximum depth to search
            player_color: Color of player to maximize
            time_limit: Optional time limit in seconds
        """
        self.search_start_time = time.time()
        self.nodes_searched = 0
        self.tt_hits = 0
        best_move = None
        
        # Iterative deepening with aspiration windows
        alpha = float('-inf')
        beta = float('inf')
        
        for current_depth in range(1, max_depth + 1):
            # Check time limit
            if time_limit and (time.time() - self.search_start_time) > time_limit:
                break
            
            try:
                # Use aspiration window after depth 2
                if current_depth > 2 and best_move:
                    # Start with narrow window around previous best score
                    window = 50
                    alpha = -window
                    beta = window
                    
                    # Try search with aspiration window
                    best_move, score = self._search_move(current_depth, player_color, alpha, beta)
                    
                    # If we fell outside window, re-search with full window
                    if score <= alpha or score >= beta:
                        best_move, score = self._search_move(current_depth, player_color,
                                                             float('-inf'), float('inf'))
                else:
                    # Full window for first few depths
                    best_move, score = self._search_move(current_depth, player_color,
                                                         float('-inf'), float('inf'))
                
                # Print search info
                elapsed = time.time() - self.search_start_time
                nps = self.nodes_searched / elapsed if elapsed > 0 else 0
                print(f"Depth {current_depth}: score={score}, nodes={self.nodes_searched}, "
                      f"TT hits={self.tt_hits}, nps={int(nps)}, move={best_move}")
                
            except Exception as e:
                print(f"Search error at depth {current_depth}: {e}")
                break
        
        return best_move
    
    def _search_move(self, depth, player_color, alpha, beta):
        """Search for best move at a specific depth."""
        best_move = None
        best_score = float('-inf') if player_color == chess.BLACK else float('inf')
        
        # Get TT move if available
        board_hash = self._get_board_hash()
        tt_entry = self.transposition_table.get(board_hash)
        tt_move = tt_entry['move'] if tt_entry else None
        
        moves = self._order_moves(list(self.board.legal_moves), 0, tt_move)
        
        for move in moves:
            self.board.push(move)
            
            if player_color == chess.BLACK:
                score = -self.minimax(depth - 1, 1, False, -beta, -alpha, do_null=True)
            else:
                score = -self.minimax(depth - 1, 1, True, -beta, -alpha, do_null=True)
            
            self.board.pop()
            
            if player_color == chess.BLACK:
                if score > best_score:
                    best_score = score
                    best_move = move
                alpha = max(alpha, score)
            else:
                if score < best_score:
                    best_score = score
                    best_move = move
                beta = min(beta, score)
            
            # Alpha-beta cutoff at root
            if alpha >= beta:
                break
        
        if not best_move and moves:
            best_move = moves[0]
        
        return best_move, best_score


# Wrapper class for Flask app compatibility
class ChessEngine:
    """Complete chess engine wrapper for web interface."""
    
    def __init__(self):
        self.board = chess.Board()
        self.engine = NV_chess_engine_V2(self.board)
        self.depth = 6  # Default search depth
        
    def get_board_fen(self):
        """Get current board position in FEN notation."""
        return self.board.fen()
    
    def get_turn(self):
        """Get whose turn it is."""
        return 'white' if self.board.turn == chess.WHITE else 'black'
    
    def is_check(self):
        """Check if current player is in check."""
        return self.board.is_check()
    
    def is_game_over(self):
        """Check if game is over."""
        return self.board.is_game_over()
    
    def get_game_result(self):
        """Get game result."""
        if not self.board.is_game_over():
            return None
        
        if self.board.is_checkmate():
            return 'Black wins' if self.board.turn == chess.WHITE else 'White wins'
        elif self.board.is_stalemate():
            return 'Stalemate - Draw'
        elif self.board.is_insufficient_material():
            return 'Insufficient material - Draw'
        elif self.board.is_seventyfive_moves():
            return '75-move rule - Draw'
        elif self.board.is_fivefold_repetition():
            return 'Fivefold repetition - Draw'
        else:
            return 'Draw'
    
    def make_move(self, move_uci):
        """Make a move on the board."""
        try:
            move = chess.Move.from_uci(move_uci)
            if move in self.board.legal_moves:
                self.board.push(move)
                return {'success': True, 'message': 'Move played'}
            else:
                return {'success': False, 'message': 'Illegal move'}
        except ValueError:
            return {'success': False, 'message': 'Invalid move format'}
    
    def make_engine_move(self):
        """Make the engine's move."""
        if self.board.is_game_over():
            return {'move': None, 'message': 'Game is over'}
        
        # Reset per-search data
        self.engine.killer_moves = [[None, None] for _ in range(100)]
        self.engine.history_table.clear()
        self.engine.nodes_searched = 0
        self.engine.tt_hits = 0
        
        # Get best move with time limit (5 seconds)
        best_move = self.engine.get_best_move(self.depth, chess.BLACK, time_limit=5.0)
        
        if best_move:
            self.board.push(best_move)
            return {'move': best_move.uci(), 'message': 'Engine move made'}
        else:
            return {'move': None, 'message': 'No legal moves'}
    
    def reset(self):
        """Reset the game to starting position."""
        self.board = chess.Board()
        self.engine.board = self.board
        self.engine.transposition_table.clear()
        self.engine.killer_moves = [[None, None] for _ in range(100)]
        self.engine.history_table.clear()
