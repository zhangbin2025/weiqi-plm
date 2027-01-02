/** V4 inference adapted from weiqi-evolution for Node/CI comparison runs. */
const BOARD_LIMIT = 19;
const ROLE_NAMES = ['primary', 'supporting', 'incidental'];

const ORT_VERSION = '1.19.2';
const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
let ortReady = null;

async function loadOrt() {
  if (ortReady) return ortReady;
  ortReady = (async () => {
    if (typeof globalThis.ort !== 'undefined') {
      globalThis.ort.env.wasm.wasmPaths = ORT_CDN;
      globalThis.ort.env.wasm.numThreads = 1;
      return globalThis.ort;
    }
    if (typeof document !== 'undefined') {
      return new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = ORT_CDN + 'ort.min.js';
        script.onload = () => {
          if (typeof globalThis.ort === 'undefined') {
            reject(new Error('ONNX Runtime Web loaded but global runtime is unavailable'));
            return;
          }
          globalThis.ort.env.wasm.wasmPaths = ORT_CDN;
          globalThis.ort.env.wasm.numThreads = 1;
          resolve(globalThis.ort);
        };
        script.onerror = () => reject(new Error('Failed to load ONNX Runtime Web from jsDelivr'));
        document.head.appendChild(script);
      });
    }
    const moduleName = 'onnxruntime-web';
    const runtime = await import(/* @vite-ignore */ moduleName);
    runtime.env.wasm.numThreads = 1;
    return runtime;
  })();
  try {
    return await ortReady;
  } catch (error) {
    ortReady = null;
    throw error;
  }
}

async function sha256(bytes) {
  if (!globalThis.crypto?.subtle) throw new Error('Web Crypto is required to verify V4 model assets');
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(digest)].map(value => value.toString(16).padStart(2, '0')).join('');
}

async function fetchBytes(url) {
  if (url.startsWith('file://')) {
    const fsModule = 'node:fs/promises';
    const urlModule = 'node:url';
    const [{ readFile }, { fileURLToPath }] = await Promise.all([import(/* @vite-ignore */ fsModule), import(/* @vite-ignore */ urlModule)]);
    const path = fileURLToPath(url);
    if (path.endsWith('.onnx')) {
      try {
        const encoded = (await readFile(path + '.base64', 'utf8')).replace(/\\s+/g, '');
        return new Uint8Array(Buffer.from(encoded, 'base64'));
      } catch (error) {
        if (error?.code !== 'ENOENT') throw error;
        return new Uint8Array(await readFile(path));
      }
    }
    return new Uint8Array(await readFile(path));
  }
  const response = await fetch(url, { headers: { Accept: 'application/vnd.github.raw' }, cache: 'no-store' });
  if (!response.ok) throw new Error('V4 model asset request failed (' + response.status + '): ' + url);
  return new Uint8Array(await response.arrayBuffer());
}

function key(x, y, size) { return y * size + x; }
function point(index, size) { return [index % size, Math.floor(index / size)]; }
function inside(size, x, y) { return x >= 0 && y >= 0 && x < size && y < size; }
function neighbors(index, size) {
  const [x, y] = point(index, size);
  return [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]
    .filter(([nx, ny]) => inside(size, nx, ny))
    .map(([nx, ny]) => key(nx, ny, size));
}
function diagonals(index, size) {
  const [x, y] = point(index, size);
  return [[x - 1, y - 1], [x + 1, y - 1], [x - 1, y + 1], [x + 1, y + 1]]
    .filter(([nx, ny]) => inside(size, nx, ny))
    .map(([nx, ny]) => key(nx, ny, size));
}
function stateFromProblem(problem) {
  const size = Number(problem.boardSize);
  if (![9, 13, 19].includes(size)) throw new Error('Unsupported V4 board size: ' + size);
  if (!['black', 'white'].includes(problem.nextPlayer) || !Array.isArray(problem.stones)) {
    throw new Error('V4 problem must include a valid board and next player');
  }
  const cells = Array(size * size).fill(null);
  for (const stone of problem.stones) {
    const x = Number(stone.x), y = Number(stone.y);
    if (!Number.isInteger(x) || !Number.isInteger(y) || !inside(size, x, y)
      || !['black', 'white'].includes(stone.color)) throw new Error('Invalid V4 board stone');
    const index = key(x, y, size);
    if (cells[index] !== null) throw new Error('Duplicate V4 board coordinate');
    cells[index] = stone.color;
  }
  return { size, cells, nextPlayer: problem.nextPlayer, koPoint: null, ply: 0, consecutivePasses: 0 };
}
function groupAndLiberties(state, start) {
  const color = state.cells[start];
  if (!color) return { stones: [], liberties: [] };
  const pending = [start], seen = new Set(), liberties = new Set();
  while (pending.length) {
    const index = pending.shift();
    if (seen.has(index)) continue;
    seen.add(index);
    for (const neighbor of neighbors(index, state.size)) {
      const value = state.cells[neighbor];
      if (value === null) liberties.add(neighbor);
      else if (value === color && !seen.has(neighbor)) pending.push(neighbor);
    }
  }
  return {
    stones: [...seen].sort((a, b) => a - b),
    liberties: [...liberties].sort((a, b) => a - b),
  };
}
function allGroups(state, color = null) {
  const seen = new Set(), groups = [];
  for (let index = 0; index < state.cells.length; index++) {
    const value = state.cells[index];
    if (!value || (color && value !== color) || seen.has(index)) continue;
    const group = groupAndLiberties(state, index);
    group.color = value;
    for (const stone of group.stones) seen.add(stone);
    groups.push(group);
  }
  return groups;
}
function applyMove(state, move) {
  if (state.consecutivePasses >= 2) throw new Error('game is over after two consecutive passes');
  if (move.color !== state.nextPlayer) throw new Error('wrong player: expected ' + state.nextPlayer + ', got ' + move.color);
  const nextPlayer = move.color === 'black' ? 'white' : 'black';
  if (move.kind === 'pass') {
    return {
      state: {
        ...state, cells: state.cells.slice(), nextPlayer, koPoint: null,
        ply: state.ply + 1, consecutivePasses: state.consecutivePasses + 1,
      },
      captured: [],
    };
  }
  if (move.kind !== 'play') throw new Error('Invalid V4 move kind');
  const x = Number(move.x), y = Number(move.y);
  if (!Number.isInteger(x) || !Number.isInteger(y) || !inside(state.size, x, y)) {
    throw new Error('Move outside V4 board: ' + x + ',' + y);
  }
  const index = key(x, y, state.size);
  if (state.cells[index] !== null) throw new Error('intersection is occupied: (' + x + ',' + y + ')');
  if (state.koPoint === index) throw new Error('simple ko recapture is forbidden');
  const cells = state.cells.slice();
  cells[index] = move.color;
  const opponent = move.color === 'black' ? 'white' : 'black';
  const captured = new Set();
  for (const neighbor of neighbors(index, state.size)) {
    if (cells[neighbor] !== opponent) continue;
    const group = groupAndLiberties({ ...state, cells }, neighbor);
    if (!group.liberties.length) for (const stone of group.stones) captured.add(stone);
  }
  for (const stone of captured) cells[stone] = null;
  const placed = { ...state, cells };
  const own = groupAndLiberties(placed, index);
  if (!own.liberties.length) throw new Error('suicide is forbidden at (' + x + ',' + y + ')');
  let koPoint = null;
  if (captured.size === 1 && own.stones.length === 1 && own.liberties.length === 1
    && own.liberties[0] === [...captured][0]) koPoint = [...captured][0];
  return {
    state: {
      ...state, cells, nextPlayer, koPoint, ply: state.ply + 1, consecutivePasses: 0,
    },
    captured: [...captured].sort((a, b) => a - b),
  };
}
function eyeAt(state, index, color) {
  if (state.cells[index] !== null) return 'not_eye';
  if (neighbors(index, state.size).some(neighbor => state.cells[neighbor] !== color)) return 'not_eye';
  const enemy = color === 'black' ? 'white' : 'black';
  const enemyDiagonals = diagonals(index, state.size).filter(diagonal => state.cells[diagonal] === enemy).length;
  const [x, y] = point(index, state.size);
  const edge = x === 0 || y === 0 || x === state.size - 1 || y === state.size - 1;
  return enemyDiagonals >= (edge ? 1 : 2) ? 'false_eye' : 'true_eye';
}
function eyeMap(state) {
  const result = new Map();
  for (const color of ['black', 'white']) {
    for (let index = 0; index < state.cells.length; index++) {
      const status = eyeAt(state, index, color);
      if (status !== 'not_eye') result.set(color + ':' + index, { color, index, status });
    }
  }
  return result;
}
function analyzeMove(state, move) {
  const beforeEyes = eyeMap(state);
  const opponent = move.color === 'black' ? 'white' : 'black';
  const beforeEnemy = allGroups(state, opponent);
  const capturedBefore = move.kind === 'play'
    ? beforeEnemy.filter(group => group.liberties.length === 1 && group.liberties[0] === key(move.x, move.y, state.size))
    : [];
  const friendlyBefore = move.kind === 'play'
    ? allGroups(state, move.color).filter(group => group.liberties.includes(key(move.x, move.y, state.size)))
    : [];
  const diagonalIndices = move.kind === 'play'
    ? [[move.x - 1, move.y - 1], [move.x + 1, move.y - 1],
      [move.x - 1, move.y + 1], [move.x + 1, move.y + 1]]
      .filter(([x, y]) => inside(state.size, x, y))
      .map(([x, y]) => key(x, y, state.size))
    : [];
  const diagonalSet = new Set(diagonalIndices);
  const friendlyDiagonalBefore = move.kind === 'play'
    ? allGroups(state, move.color).filter(group => group.stones.some(stone => diagonalSet.has(stone)))
    : [];
  const opponentSharedBefore = move.kind === 'play'
    ? beforeEnemy.filter(group => group.liberties.includes(key(move.x, move.y, state.size)))
    : [];
  const outcome = applyMove(state, move);
  const afterEyes = eyeMap(outcome.state);
  const eyeChanges = [];
  const eyeKeys = new Set([...beforeEyes.keys(), ...afterEyes.keys()]);
  for (const id of eyeKeys) {
    const before = beforeEyes.get(id)?.status || 'not_eye';
    const after = afterEyes.get(id)?.status || 'not_eye';
    if (before !== after) {
      const [color, rawIndex] = id.split(':');
      eyeChanges.push({ color, index: Number(rawIndex), before, after });
    }
  }
  const ownGroup = move.kind === 'play'
    ? groupAndLiberties(outcome.state, key(move.x, move.y, state.size))
    : { stones: [], liberties: [] };
  const afterEnemy = allGroups(outcome.state, opponent);
  const enemyAtari = afterEnemy.filter(group => group.liberties.length === 1
    && beforeEnemy.some(previous => previous.liberties.length > 1
      && previous.stones.some(stone => group.stones.includes(stone))));
  return {
    outcome, capturedBefore, friendlyBefore, friendlyDiagonalBefore, opponentSharedBefore, ownGroup, eyeChanges, enemyAtari,
    beforeEyes,
  };
}
function groupIdentity(group) {
  return group.color + ':' + group.stones.join(',');
}
function ownedTrueEyeKeys(state) {
  const groups = allGroups(state);
  const groupByStone = new Map();
  for (const group of groups) {
    for (const stone of group.stones) groupByStone.set(stone, group);
  }
  const result = new Set();
  for (const eye of eyeMap(state).values()) {
    if (eye.status !== 'true_eye') continue;
    const owners = new Set();
    for (const neighbor of neighbors(eye.index, state.size)) {
      if (state.cells[neighbor] !== eye.color) continue;
      const group = groupByStone.get(neighbor);
      if (group && group.color === eye.color) owners.add(groupIdentity(group));
    }
    if (owners.size === 1) result.add(eye.color + ':' + eye.index);
  }
  return result;
}
function describeGroup(group, size) {
  return {
    color: group.color,
    stones: group.stones.map(index => point(index, size)),
    liberties: group.liberties.map(index => point(index, size)),
    libertyCount: group.liberties.length,
  };
}
function groupsWithTwoTrueEyes(state) {
  const groups = allGroups(state);
  const eyesByGroup = new Map(groups.map(group => [groupIdentity(group), []]));
  for (const eye of eyeMap(state).values()) {
    if (eye.status !== 'true_eye') continue;
    const owners = new Map();
    for (const neighbor of neighbors(eye.index, state.size)) {
      if (state.cells[neighbor] !== eye.color) continue;
      const group = groups.find(item => item.color === eye.color && item.stones.includes(neighbor));
      if (group) owners.set(groupIdentity(group), group);
    }
    if (owners.size === 1) eyesByGroup.get(owners.keys().next().value).push(eye.index);
  }
  return groups
    .filter(group => (eyesByGroup.get(groupIdentity(group)) || []).length >= 2)
    .map(group => ({
      color: group.color,
      stones: group.stones.map(index => point(index, state.size)),
      eyePoints: eyesByGroup.get(groupIdentity(group)).map(index => point(index, state.size)),
    }));
}
function findEdgeNetCaptureCandidates(state, attackerColor) {
  const defenderColor = attackerColor === 'black' ? 'white' : 'black';
  const candidates = [];
  for (const group of allGroups(state, defenderColor)) {
    if (group.stones.length < 2 || group.liberties.length !== 2) continue;
    const touchesEdge = group.stones.some(index => {
      const [x, y] = point(index, state.size);
      return x === 0 || y === 0 || x === state.size - 1 || y === state.size - 1;
    });
    if (!touchesEdge) continue;
    const escapeRefutations = [];
    let everyEscapeRefuted = true;
    for (const escapeIndex of group.liberties) {
      const [escapeX, escapeY] = point(escapeIndex, state.size);
      let defenderOutcome;
      try {
        defenderOutcome = applyMove(state, {
          kind: 'play', color: defenderColor, x: escapeX, y: escapeY,
        });
      } catch {
        escapeRefutations.push({ escapePoint: [escapeX, escapeY], legal: false });
        continue;
      }
      const defendedGroup = groupAndLiberties(defenderOutcome.state, escapeIndex);
      if (!defendedGroup.stones.length) {
        escapeRefutations.push({ escapePoint: [escapeX, escapeY], captured: true });
        continue;
      }
      let refutation = null;
      for (const attackIndex of defendedGroup.liberties) {
        const [attackX, attackY] = point(attackIndex, state.size);
        let attackOutcome;
        try {
          attackOutcome = applyMove(defenderOutcome.state, {
            kind: 'play', color: attackerColor, x: attackX, y: attackY,
          });
        } catch {
          continue;
        }
        const attackedGroup = groupAndLiberties(attackOutcome.state, escapeIndex);
        if (!attackedGroup.stones.length) {
          refutation = {
            attackReply: [attackX, attackY],
            capturedStones: attackOutcome.captured.map(index => point(index, state.size)),
          };
          break;
        }
        if (attackedGroup.liberties.length !== 1) continue;
        const finalEscapeIndex = attackedGroup.liberties[0];
        const [finalEscapeX, finalEscapeY] = point(finalEscapeIndex, state.size);
        let finalDefenderOutcome;
        try {
          finalDefenderOutcome = applyMove(attackOutcome.state, {
            kind: 'play', color: defenderColor, x: finalEscapeX, y: finalEscapeY,
          });
        } catch {
          continue;
        }
        const finalGroup = groupAndLiberties(finalDefenderOutcome.state, finalEscapeIndex);
        if (!finalGroup.stones.length) continue;
        for (const finalAttackIndex of finalGroup.liberties) {
          const [finalAttackX, finalAttackY] = point(finalAttackIndex, state.size);
          let finalAttackOutcome;
          try {
            finalAttackOutcome = applyMove(finalDefenderOutcome.state, {
              kind: 'play', color: attackerColor, x: finalAttackX, y: finalAttackY,
            });
          } catch {
            continue;
          }
          if (!groupAndLiberties(finalAttackOutcome.state, finalEscapeIndex).stones.length) {
            refutation = {
              attackReply: [attackX, attackY],
              defenderLastLiberty: [finalEscapeX, finalEscapeY],
              finalCapture: {
                move: [finalAttackX, finalAttackY],
                capturedStones: finalAttackOutcome.captured.map(index => point(index, state.size)),
              },
            };
            break;
          }
        }
        if (refutation) break;
      }
      if (refutation) escapeRefutations.push({ escapePoint: [escapeX, escapeY], refutation });
      else {
        everyEscapeRefuted = false;
        escapeRefutations.push({ escapePoint: [escapeX, escapeY], refuted: false });
      }
    }
    if (everyEscapeRefuted && escapeRefutations.length === 2) {
      candidates.push({
        color: defenderColor,
        stones: group.stones.map(index => point(index, state.size)),
        escapePoints: group.liberties.map(index => point(index, state.size)),
        escapeRefutations,
        searchDepth: 3,
        scope: 'edge-group-direct-liberty-responses-only',
      });
    }
  }
  return candidates;
}

function findSnapbackSequences(steps) {
  const results = [];
  for (let captureIndex = 0; captureIndex + 1 < steps.length; captureIndex++) {
    const opponentCapture = steps[captureIndex];
    const recapture = steps[captureIndex + 1];
    if (opponentCapture.move.kind !== 'play' || recapture.move.kind !== 'play'
      || opponentCapture.move.color === recapture.move.color) continue;
    const recapturePoint = [recapture.move.x, recapture.move.y];
    const capturedGroup = opponentCapture.capturedGroupsBefore.find(group =>
      group.color === recapture.move.color
      && group.stones.some(stone => stone[0] === recapturePoint[0] && stone[1] === recapturePoint[1]));
    const recapturePointWasCaptured = opponentCapture.capturedStones.some(stone =>
      stone[0] === recapturePoint[0] && stone[1] === recapturePoint[1]);
    if (!capturedGroup || !recapturePointWasCaptured || recapture.capturedStones.length < 2) continue;
    let throwInMoveIndex = null;
    for (let previous = captureIndex - 1; previous >= 0; previous--) {
      const move = steps[previous].move;
      if (move.kind === 'play' && move.color === recapture.move.color
        && move.x === recapturePoint[0] && move.y === recapturePoint[1]) {
        throwInMoveIndex = previous;
        break;
      }
    }
    results.push({
      throwInMoveIndex,
      opponentCaptureMoveIndex: captureIndex,
      recaptureMoveIndex: captureIndex + 1,
      sacrificedStoneSource: throwInMoveIndex === null ? 'initial-position' : 'variation',
      sacrificedGroupSize: capturedGroup.stones.length,
      capturedThrowInStones: opponentCapture.capturedStones,
      recapturedStones: recapture.capturedStones,
    });
  }
  return results;
}

function findUnreturnableConnections(steps) {
  const results=[];
  for(let index=0;index<steps.length-1;index++) {
    const step=steps[index],group=step.ownGroupAfter;
    if(step.move.kind!=='play'||!group||group.libertyCount>2) continue;
    const directJoin=step.friendlyGroupsJoinedBefore.length>0;
    const diagonalContact=step.friendlyGroupsDiagonalContactsBefore.length>0;
    if(!directJoin&&!diagonalContact) continue;
    const stones=group.stones||[];
    for(let laterIndex=index+1;laterIndex<steps.length;laterIndex++) {
      const later=steps[laterIndex];
      if(later.move.color===step.move.color||later.move.kind==='pass') continue;
      const capturedGroup=later.capturedGroupsBefore.find(candidate=>
        candidate.color===step.move.color
        &&stones.every(stone=>candidate.stones.some(pointValue=>
          pointValue[0]===stone[0]&&pointValue[1]===stone[1]))
      );
      const capturedAll=stones.every(stone=>later.capturedStones.some(pointValue=>
        pointValue[0]===stone[0]&&pointValue[1]===stone[1]));
      if(!capturedGroup||!capturedAll) continue;
      results.push({
        moveIndex:index,
        move:step.move,
        connectionType:directJoin
          ?(step.friendlyGroupsJoinedBefore.length>1?'merge':'join')
          :'diagonal_contact',
        connectedGroupSize:stones.length,
        libertyCountAfterMove:group.libertyCount,
        capturedAtMoveIndex:laterIndex,
        capturedStones:later.capturedStones,
        proofScope:'provided_variation',
        captureLineMoves:steps.slice(index+1,laterIndex+1).map(item=>item.move),
      });
      break;
    }
  }
  return results;
}
export 
function findThrowInCaptureEvidence(playedState, move) {
  if (move.kind !== 'play') return null;
  const throwInIndex = key(move.x, move.y, playedState.size);
  const ownGroup = groupAndLiberties(playedState, throwInIndex);
  if (ownGroup.liberties.length !== 1) return null;
  const captureIndex = ownGroup.liberties[0];
  const [captureX, captureY] = point(captureIndex, playedState.size);
  const opponent = move.color === 'black' ? 'white' : 'black';
  let opponentCapture;
  try {
    opponentCapture = applyMove(playedState, {kind:'play',color:opponent,x:captureX,y:captureY});
  } catch {
    return null;
  }
  if (!ownGroup.stones.every(stone => opponentCapture.captured.includes(stone))) return null;
  let recapturedOpponentStones=[];
  try {
    const recapture=applyMove(opponentCapture.state,{kind:'play',color:move.color,x:move.x,y:move.y});
    recapturedOpponentStones=recapture.captured.map(index=>point(index,playedState.size));
  } catch {}
  return {
    throwInPoint:[move.x,move.y],
    capturePoint:[captureX,captureY],
    throwInStones:ownGroup.stones.map(index=>point(index,playedState.size)),
    capturedThrowInStones:opponentCapture.captured.map(index=>point(index,playedState.size)),
    snapback:recapturedOpponentStones.length>0,
    recapturedOpponentStones,
  };
}
export 
function findThrowInSnapbackCandidate(playedState, move) {
  const evidence=findThrowInCaptureEvidence(playedState,move);
  if(!evidence?.snapback) return null;
  return {
    throwInPoint:evidence.throwInPoint,
    capturePoint:evidence.capturePoint,
    throwInStones:evidence.throwInStones,
    capturedThrowInStones:evidence.capturedThrowInStones,
    recapturedOpponentStones:evidence.recapturedOpponentStones,
  };
}
function analyzeNetSequenceLine(initialState, targetStones, moves, attackerColor) {
  const targetColor = initialState.cells[targetStones[0]];
  if (!targetColor || targetColor === attackerColor) return null;
  const original = new Set(targetStones);
  const trackedGroups = position => allGroups(position, targetColor)
    .filter(group => group.stones.some(stone => original.has(stone)));
  const trackedLiberties = position => new Set(
    trackedGroups(position).flatMap(group => group.liberties),
  );
  const plies = [];
  let current = initialState;
  try {
    for (const move of moves) {
      const before = current;
      const outcome = applyMove(before, move);
      current = outcome.state;
      plies.push({ move, before, after: current });
    }
  } catch {
    return null;
  }

  const escapeMoves = [];
  const refutedEscapeMoves = [];
  const attackReplies = [];
  const extensionMoves = [];
  const extensionReplyValid = [];
  for (let index = 0; index < plies.length; index++) {
    const ply = plies[index];
    const move = ply.move;
    if (move.kind !== 'play' || move.color !== targetColor) continue;
    const beforeLiberties = trackedLiberties(ply.before);
    const afterGroups = trackedGroups(ply.after);
    const afterStones = new Set(afterGroups.flatMap(group => group.stones));
    const movePoint = key(move.x, move.y, initialState.size);
    if (!beforeLiberties.has(movePoint) || !afterStones.has(movePoint)) continue;

    escapeMoves.push(move);
    const reply = plies[index + 1];
    if (!reply || reply.move.kind !== 'play' || reply.move.color !== attackerColor) {
      extensionMoves.push(move);
      extensionReplyValid.push(false);
      continue;
    }
    attackReplies.push(reply.move);
    const replyGroups = trackedGroups(reply.after);
    const replyLiberties = trackedLiberties(reply.after);
    const refuted = !replyGroups.length || replyLiberties.size < trackedLiberties(ply.after).size;
    if (refuted) refutedEscapeMoves.push(move);

    const afterLiberties = trackedLiberties(ply.after);
    if (afterLiberties.size > beforeLiberties.size && afterLiberties.size >= 2) {
      extensionMoves.push(move);
      extensionReplyValid.push(!replyGroups.length || replyLiberties.size === 1);
    }
  }

  let ladder = false;
  if (extensionMoves.length >= 4) {
    for (let start = 0; start <= extensionMoves.length - 4; start++) {
      const window = extensionMoves.slice(start, start + 4);
      const deltas = window.slice(1).map((right, offset) => [
        right.x - window[offset].x,
        right.y - window[offset].y,
      ]);
      const axes = deltas.map(([dx, dy]) => dx && !dy ? 'x' : dy && !dx ? 'y' : 'other');
      const valid = extensionReplyValid.slice(start, start + 4).every(Boolean);
      const alternating = axes.join(',') === 'x,y,x' || axes.join(',') === 'y,x,y';
      const unitSteps = deltas.every(([dx, dy]) => Math.abs(dx) + Math.abs(dy) === 1);
      const sameXDirection = new Set(deltas.filter(([dx]) => dx).map(([dx]) => dx)).size <= 1;
      const sameYDirection = new Set(deltas.filter(([, dy]) => dy).map(([, dy]) => dy)).size <= 1;
      if (valid && alternating && unitSteps && sameXDirection && sameYDirection) {
        ladder = true;
        break;
      }
    }
  }

  const finalGroups = trackedGroups(current);
  const targetCaptured = finalGroups.length === 0;
  const finalLiberties = trackedLiberties(current).size;
  let status = 'unresolved';
  let reason = 'supplied_line_does_not_finish_a_net_capture';
  if (ladder) {
    status = targetCaptured ? 'ladder_capture_line' : 'ladder_candidate';
    reason = 'verified_ladder_staircase_is_not_a_net_label';
  } else if (escapeMoves.length < 2) {
    status = 'not_net';
    reason = 'insufficient_escape_branches_for_net_label';
  } else if (extensionMoves.length >= 2 && extensionReplyValid.filter(Boolean).length >= 2) {
    status = 'not_net';
    reason = 'repeated_atari_sequence_is_not_a_net_without_ladder_proof';
  } else if (!refutedEscapeMoves.length) {
    reason = 'no_escape_reply_refuted_by_a_liberty_reduction_or_capture';
  } else if (targetCaptured) {
    status = 'net_capture_line';
    reason = 'supplied_line_shows_escape_attempts_refuted_before_target_capture';
  } else if (finalLiberties === 1) {
    status = 'net_candidate';
    reason = 'supplied_line_shows_refuted_escape_and_final_atari_without_capture';
  }
  // Return line candidates to the tactical layer. Only completed line/search evidence
  // is promoted to a named net or ladder in the language-facing facts.
  if (!['net_capture_line','net_candidate','ladder_candidate','ladder_capture_line'].includes(status)) return null;
  return {
    status,
    attacker: attackerColor,
    targetColor,
    targetStones: [...original].sort((a, b) => a - b).map(index => point(index, initialState.size)),
    escapeMoves: escapeMoves.map(move => ({ color: move.color, x: move.x, y: move.y })),
    refutedEscapeMoves: refutedEscapeMoves.map(move => ({ color: move.color, x: move.x, y: move.y })),
    attackReplies: attackReplies.map(move => ({ color: move.color, x: move.x, y: move.y })),
    targetCaptured,
    finalLiberties,
    ladderStatus: ladder ? (targetCaptured ? 'ladder_capture_line' : 'ladder_candidate') : 'not_ladder',
    reason,
    scope: 'supplied-variation-line-only',
  };
}
function findSequenceCandidates(problem, moves) {
  const initialState = stateFromProblem(problem);
  const attacker = initialState.nextPlayer;
  const defender = attacker === 'black' ? 'white' : 'black';
  return allGroups(initialState, defender)
    .filter(group => group.liberties.length >= 2 && group.liberties.length <= 4)
    .map(group => analyzeNetSequenceLine(initialState, group.stones, moves, attacker))
    .filter(Boolean);
}
function findNetSequenceEvidence(problem, moves) {
  return findSequenceCandidates(problem,moves).filter(item=>item.status==='net_capture_line');
}
function findNetSequenceCandidates(problem, moves) {
  return findSequenceCandidates(problem,moves).filter(item=>item.status==='net_candidate');
}
function findLadderSequenceEvidence(problem, moves) {
  return findSequenceCandidates(problem,moves)
    .filter(item=>item.status==='ladder_candidate'||item.status==='ladder_capture_line');
}
function analyzeAtariChaseLine(initialState,targetStones,moves,attackerColor) {
  const targetColor=initialState.cells[targetStones[0]];
  if(!targetColor||targetColor===attackerColor) return null;
  const original=new Set(targetStones);
  const trackedGroups=position=>allGroups(position,targetColor).filter(group=>group.stones.some(stone=>original.has(stone)));
  const trackedLiberties=position=>new Set(trackedGroups(position).flatMap(group=>group.liberties));
  const atariMoves=[],extensionMoves=[];
  let current=initialState;
  try {
    for(const move of moves) {
      const beforeLiberties=trackedLiberties(current);
      const outcome=applyMove(current,move);
      current=outcome.state;
      const afterGroups=trackedGroups(current);
      const afterLiberties=trackedLiberties(current);
      if(move.kind!=='play') continue;
      if(move.color===attackerColor&&beforeLiberties.size>1&&afterLiberties.size===1)
        atariMoves.push({color:move.color,x:move.x,y:move.y,libertyCountAfter:1});
      const movePoint=key(move.x,move.y,initialState.size);
      if(move.color===targetColor&&beforeLiberties.has(movePoint)
        &&afterGroups.some(group=>group.stones.includes(movePoint))
        &&afterLiberties.size>beforeLiberties.size)
        extensionMoves.push({color:move.color,x:move.x,y:move.y,libertyCountAfter:afterLiberties.size});
    }
  } catch { return null; }
  if(!atariMoves.length) return null;
  const targetCaptured=trackedGroups(current).length===0;
  return {
    status:atariMoves.length>=2&&extensionMoves.length>=1
      ?(targetCaptured?'atari_chase_capture_line':'atari_chase_candidate'):'single_atari',
    attacker:attackerColor,targetColor,
    targetStones:[...original].sort((a,b)=>a-b).map(index=>point(index,initialState.size)),
    atariMoves,extensionMoves,targetCaptured,
    finalLiberties:trackedLiberties(current).size,
    scope:'supplied-variation-line-only',
  };
}
function findAtariChaseSequenceEvidence(problem,moves) {
  const initialState=stateFromProblem(problem);
  const attacker=initialState.nextPlayer;
  const defender=attacker==='black'?'white':'black';
  return allGroups(initialState,defender)
    .filter(group=>group.liberties.length>=1&&group.liberties.length<=4)
    .map(group=>analyzeAtariChaseLine(initialState,group.stones,moves,attacker))
    .filter(Boolean)
    .sort((a,b)=>b.atariMoves.length-a.atariMoves.length||b.extensionMoves.length-a.extensionMoves.length)
    .slice(0,4);
}
function analyzeLibertyChase(initialState,targetStones,attackerColor,maxDepth=14,maxNodes=2400) {
  if(!targetStones.length) return null;
  const targetColor=initialState.cells[targetStones[0]];
  if(!targetColor||targetColor===attackerColor||targetStones.some(stone=>initialState.cells[stone]!==targetColor)) return null;
  const original=new Set(targetStones);
  const targetGroups=position=>allGroups(position,targetColor).filter(group=>group.stones.some(stone=>original.has(stone)));
  const targetLiberties=position=>new Set(targetGroups(position).flatMap(group=>group.liberties));
  let nodes=0,defenderRepliesExamined=0;
  const path=new Set();
  const search=(position,depth)=>{
    const groups=targetGroups(position);
    if(!groups.length) return {status:'captured',line:[],reason:'all_target_stones_captured'};
    if(position.consecutivePasses>=2) return {status:'unresolved',line:[],reason:'game_ended_before_capture'};
    if(depth>=maxDepth) return {status:'unresolved',line:[],reason:'depth_limit'};
    if(nodes>=maxNodes) return {status:'unresolved',line:[],reason:'node_limit'};
    const fingerprint=position.cells.join(',')+'|'+position.nextPlayer+'|'+String(position.koPoint)+'|'+String(position.consecutivePasses);
    if(path.has(fingerprint)) return {status:'unresolved',line:[],reason:'repeated_position'};
    path.add(fingerprint);nodes+=1;
    const finish=result=>{path.delete(fingerprint);return result;};
    const liberties=targetLiberties(position);
    if(position.nextPlayer===attackerColor) {
      const useful=[];
      const addUseful=move=>{
        if(!useful.some(item=>item.x===move.x&&item.y===move.y)) useful.push(move);
      };
      for(const index of [...liberties].sort((a,b)=>a-b)) {
        const [x,y]=point(index,position.size),move={kind:'play',color:attackerColor,x,y};
        try {
          const outcome=applyMove(position,move);
          if(!targetGroups(outcome.state).length||targetLiberties(outcome.state).size<liberties.size) addUseful(move);
        } catch {}
      }
      // A defender may save an apparent escape by capturing the attacking
      // stone that occupies the vital point. Before declaring the target safe,
      // allow the attacker to connect/save an adjacent attacking group in atari.
      // Only local groups touching the tracked target are considered; all legal
      // defender replies are still searched after each such saving move.
      const targetStoneSet=new Set(groups.flatMap(group=>group.stones));
      const adjacentLowLibertyGroups=allGroups(position,attackerColor).filter(group=>
        group.liberties.length>=1&&group.liberties.length<=2
        && group.stones.some(stone=>neighbors(stone,position.size).some(next=>targetStoneSet.has(next)))
      );
      for(const group of adjacentLowLibertyGroups) {
        for(const liberty of group.liberties) {
          const [x,y]=point(liberty,position.size);
          const move={kind:'play',color:attackerColor,x,y};
          try {
            const outcome=applyMove(position,move);
            const savedGroup=allGroups(outcome.state,attackerColor).find(item=>
              item.stones.some(stone=>group.stones.includes(stone))
            );
            if(savedGroup&&savedGroup.liberties.length>group.liberties.length
              &&savedGroup.liberties.length>1&&targetGroups(outcome.state).length) addUseful(move);
          } catch {}
        }
      }
      if(!useful.length) return finish({status:'not_forced',line:[],reason:'no_liberty_reducing_or_atari_saving_attack'});
      let unresolvedReason=null,firstSurvivalLine=null;
      for(const move of useful) {
        const outcome=applyMove(position,move),result=search(outcome.state,depth+1);
        if(result.status==='captured') return finish({...result,line:[move,...result.line]});
        if(result.status==='unresolved'&&unresolvedReason===null) unresolvedReason=result.reason;
        if(result.status==='not_forced'&&firstSurvivalLine===null) firstSurvivalLine=[move,...result.line];
      }
      return finish(unresolvedReason
        ?{status:'unresolved',line:[],reason:unresolvedReason}
        :{status:'not_forced',line:firstSurvivalLine||[],reason:'attacker_has_no_forced_capture'});
    }
    const replies=[];
    const targetStoneSet=new Set(groups.flatMap(group=>group.stones));
    const adjacentAttackerStones=new Set(allGroups(position,attackerColor)
      .filter(group=>group.stones.some(stone=>neighbors(stone,position.size).some(next=>targetStoneSet.has(next))))
      .flatMap(group=>group.stones));
    for(let index=0;index<position.cells.length;index++) {
      if(position.cells[index]!==null) continue;
      const [x,y]=point(index,position.size),move={kind:'play',color:position.nextPlayer,x,y};
      try {
        const outcome=applyMove(position,move);
        const capturesAdjacentAttacker=outcome.captured.some(stone=>adjacentAttackerStones.has(stone));
        // A local defense is relevant if it extends/changes the target group
        // or counter-captures an attacking group touching it. Unrelated moves
        // are represented by pass/tenuki; external ko threats remain outside
        // this bounded local solver's scope.
        if(liberties.has(index)||capturesAdjacentAttacker) {
          replies.push({move,outcome,priority:liberties.has(index)?0:1});
        }
      } catch {}
    }
    replies.sort((a,b)=>a.priority-b.priority);
    const passMove={kind:'pass',color:position.nextPlayer};
    try { replies.push({move:passMove,outcome:applyMove(position,passMove),priority:2}); } catch {}
    if(!replies.length) return finish({status:'unresolved',line:[],reason:'no_legal_defender_reply'});
    let firstUnresolved=null,firstCaptureLine=null;
    for(const reply of replies) {
      defenderRepliesExamined+=1;
      const result=search(reply.outcome.state,depth+1);
      if(result.status==='not_forced')
        return finish({status:'not_forced',line:[reply.move,...result.line],reason:'defender_has_surviving_reply'});
      if(result.status==='unresolved'&&firstUnresolved===null)
        firstUnresolved={status:'unresolved',line:[reply.move,...result.line],reason:result.reason};
      else if(result.status==='captured'&&firstCaptureLine===null)
        firstCaptureLine=[reply.move,...result.line];
    }
    if(firstUnresolved) return finish(firstUnresolved);
    return finish({status:'captured',line:firstCaptureLine||[],reason:'all_legal_defenses_captured'});
  };
  const result=search(initialState,0);
  return {
    status:result.status,attacker:attackerColor,targetColor,
    targetStones:[...original].sort((a,b)=>a-b).map(index=>point(index,initialState.size)),
    principalVariation:result.line.map(move=>({kind:move.kind,color:move.color,...(move.kind==='play'?{x:move.x,y:move.y}:{})})),
    nodes,maxDepth,defenderRepliesExamined,reason:result.reason,
    scope:'bounded-local-defender-replies-simple-ko-only',
  };
}
function findLibertyChaseEvidence(initialState,finalState,moves,steps,attackerColor,atariEvidence,ladderEvidence,netCandidates) {
  const defender=attackerColor==='black'?'white':'black';
  const candidates=new Map();
  const initialGroups=allGroups(initialState,defender);
  const priority={vital_point:0,local:1,single_atari:2,atari_chase:3,net:4,ladder:5};
  const addCandidate=(points,kind,meta=null)=>{
    if(!Array.isArray(points)||!points.length) return;
    const indices=points.map(([x,y])=>key(x,y,initialState.size));
    const keyValue=indices.slice().sort((a,b)=>a-b).join(',');
    const old=candidates.get(keyValue);
    if(!old||priority[kind]>priority[old.kind]) candidates.set(keyValue,{indices,kind,meta});
  };
  const upsert=(list,record)=>{
    const keyValue=(record.targetStones||[]).map(point=>point.join(',')).join(';');
    const index=list.findIndex(item=>(item.targetStones||[]).map(point=>point.join(',')).join(';')===keyValue);
    if(index>=0) list[index]={...list[index],...record};
    else list.push(record);
  };
  for(const item of atariEvidence) addCandidate(item.targetStones,item.status==='atari_chase_candidate'?'atari_chase':'single_atari',item);
  for(const item of ladderEvidence) addCandidate(item.targetStones,'ladder',item);
  for(const item of netCandidates) addCandidate(item.targetStones,'net',item);
  // A move can occupy a group's vital liberty without immediately putting it
  // in atari. For a one-move problem, still read every legal defender reply
  // before deciding whether the affected group can survive. This remains a
  // bounded liberty-reduction search, not a general life/death solver.
  if(moves.length===1&&moves[0]?.kind==='play') {
    const vitalPoint=key(moves[0].x,moves[0].y,initialState.size);
    for(const group of initialGroups) {
      if(group.liberties.includes(vitalPoint)) {
        addCandidate(group.stones.map(index=>point(index,initialState.size)),'vital_point');
      }
    }
  }
  const lastStep=steps[steps.length-1];
  if(lastStep) {
    for(const group of lastStep.enemyGroupsPutInAtariAfter||[]) if(group.color===defender) addCandidate(group.stones,'single_atari',group);
    for(const candidate of lastStep.netCaptureCandidates||[]) addCandidate(candidate.stones,'local',candidate);
  }
  const libertyChaseEvidence=[];
  const syntheticProblem={boardSize:initialState.size,nextPlayer:initialState.nextPlayer,stones:initialState.cells.map((color,index)=>color?{x:index%initialState.size,y:Math.floor(index/initialState.size),color}:null).filter(Boolean)};
  const netSequenceEvidence=findNetSequenceEvidence(syntheticProblem,moves);
  const ladderSequenceEvidence=[...ladderEvidence];
  for(const candidate of [...candidates.values()].slice(0,2)) {
    const currentGroups=allGroups(finalState,defender).filter(group=>group.stones.some(stone=>candidate.indices.includes(stone)));
    if(!currentGroups.length) continue;
    const targetStones=currentGroups.flatMap(group=>group.stones);
    const targetLibertySet=new Set(currentGroups.flatMap(group=>group.liberties));
    if(targetLibertySet.size<1||targetLibertySet.size>4) {
      libertyChaseEvidence.push({
        status:'unresolved',candidateType:candidate.kind,
        targetStones:targetStones.map(index=>point(index,initialState.size)),
        targetLibertyCount:targetLibertySet.size,
        reason:'target_liberty_count_out_of_search_bounds',
        scope:'bounded-local-defender-replies-simple-ko-only',nodes:0,maxDepth:14,
      });
      continue;
    }
    const search=analyzeLibertyChase(finalState,targetStones,attackerColor,14,2400);
    if(!search) continue;
    libertyChaseEvidence.push({...search,candidateType:candidate.kind});
    if(search.status!=='captured') continue;
    const originalGroup=initialGroups.find(group=>group.stones.some(stone=>candidate.indices.includes(stone)));
    if(!originalGroup) continue;
    const fullLine=moves.concat(search.principalVariation);
    const fullFacts=analyzeNetSequenceLine(initialState,originalGroup.stones,fullLine,attackerColor);
    const searchFields={scope:search.scope,principalVariation:search.principalVariation,defenderRepliesExamined:search.defenderRepliesExamined,nodes:search.nodes,maxDepth:search.maxDepth};
    if(fullFacts&&fullFacts.status==='ladder_capture_line') {
      upsert(ladderSequenceEvidence,{...fullFacts,status:'ladder_capture_search',...searchFields});
      continue;
    }
    if(fullFacts&&fullFacts.status==='net_capture_line') {
      upsert(netSequenceEvidence,{...fullFacts,status:'net_capture_search',...searchFields});
      continue;
    }
    const meta=candidate.meta||{};
    const escapeMoves=meta.escapeMoves||meta.escapePoints?.map(([x,y])=>({color:defender,x,y}))||[];
    const refutedEscapeMoves=meta.refutedEscapeMoves||meta.escapeRefutations?.map(item=>({escapePoint:item.escapePoint,refutation:item.refutation}))||[];
    const attackReplies=meta.attackReplies||meta.escapeRefutations?.map(item=>item.refutation?.attackReply).filter(Boolean)||[];
    if((candidate.kind==='local'||candidate.kind==='net')&&escapeMoves.length>=2&&refutedEscapeMoves.length===escapeMoves.length) {
      upsert(netSequenceEvidence,{
        status:'net_capture_search',attacker:attackerColor,targetColor:defender,
        targetStones:targetStones.map(index=>point(index,initialState.size)),
        targetCaptured:true,ladderStatus:'not_ladder',escapeMoves,refutedEscapeMoves,attackReplies,
        finalLiberties:0,reason:'candidate escape branches and all legal defender replies confirmed captured',
        candidateType:candidate.kind,...searchFields,
      });
    }
  }
  return {libertyChaseEvidence,netSequenceEvidence,ladderSequenceEvidence};
}
function analyzePassReplyCounterfactual(problem,firstMove) {
  if(!firstMove||firstMove.kind!=='play') return null;
  const initialState=stateFromProblem(problem);
  const passer=initialState.nextPlayer;
  if(firstMove.color!==passer) return {status:'unavailable',reason:'first move is not by the initial player'};
  const responder=passer==='black'?'white':'black';
  let responseState;
  try {
    const passed=applyMove(initialState,{kind:'pass',color:passer}).state;
    responseState=applyMove(passed,{kind:'play',color:responder,x:firstMove.x,y:firstMove.y}).state;
  } catch(error) {
    return {status:'illegal_reply',passer,responder,replyMove:{x:firstMove.x,y:firstMove.y},reason:String(error?.message||error)};
  }
  const replyIndex=key(firstMove.x,firstMove.y,initialState.size);
  const targetGroup=allGroups(responseState,responder).find(group=>group.stones.includes(replyIndex));
  if(!targetGroup) return {status:'no_target_group',passer,responder,replyMove:{x:firstMove.x,y:firstMove.y}};
  const search=analyzeLibertyChase(responseState,targetGroup.stones,passer,14,2400);
  let continuationState=responseState;
  for(const move of search?.principalVariation||[]) {
    try { continuationState=applyMove(continuationState,move).state; }
    catch { break; }
  }
  const finalTargetGroups=allGroups(continuationState,responder)
    .filter(group=>group.stones.some(stone=>targetGroup.stones.includes(stone)));
  const positionProtectedGroups=groupsWithTwoSuicideProtectedLiberties(continuationState);
  const positionGroupsWithTwoProtectedLiberties=groupsWithTwoProtectedLiberties(continuationState);
  const positionEyeInvasionEvidence=analyzeGroupEyeInvasions(continuationState);
  const positionTrueEyeGroups=groupsWithTwoTrueEyes(continuationState);
  const protectedGroups=positionProtectedGroups
    .filter(group=>group.color===responder&&group.stones.some(([x,y])=>targetGroup.stones.includes(key(x,y,initialState.size))));
  const protectedLibertyGroups=positionGroupsWithTwoProtectedLiberties
    .filter(group=>group.color===responder&&group.stones.some(([x,y])=>targetGroup.stones.includes(key(x,y,initialState.size))));
  const eyeInvasionEvidence=positionEyeInvasionEvidence
    .filter(group=>group.targetColor===responder&&group.targetStones.some(([x,y])=>targetGroup.stones.includes(key(x,y,initialState.size))));
  const trueEyeGroups=positionTrueEyeGroups
    .filter(group=>group.color===responder&&group.stones.some(([x,y])=>targetGroup.stones.includes(key(x,y,initialState.size))));
  const adjacentFriendlyIndices=[[firstMove.x-1,firstMove.y],[firstMove.x+1,firstMove.y],[firstMove.x,firstMove.y-1],[firstMove.x,firstMove.y+1]]
    .filter(([x,y])=>x>=0&&y>=0&&x<initialState.size&&y<initialState.size)
    .map(([x,y])=>key(x,y,initialState.size));
  const adjacentFriendlyGroups=allGroups(initialState,passer)
    .filter(group=>group.stones.some(stone=>adjacentFriendlyIndices.includes(stone)));
  const friendlyStoneSet=new Set(adjacentFriendlyGroups.flatMap(group=>group.stones));
  const friendlyGroupsAfter=allGroups(continuationState,passer)
    .filter(group=>group.stones.some(stone=>friendlyStoneSet.has(stone)));
  const friendlyTrueEyeGroups=positionTrueEyeGroups
    .filter(group=>group.color===passer&&group.stones.some(([x,y])=>friendlyStoneSet.has(key(x,y,initialState.size))));
  const friendlyProtectedGroups=positionProtectedGroups
    .filter(group=>group.color===passer&&group.stones.some(([x,y])=>friendlyStoneSet.has(key(x,y,initialState.size))));
  const friendlyProtectedLibertyGroups=positionGroupsWithTwoProtectedLiberties
    .filter(group=>group.color===passer&&group.stones.some(([x,y])=>friendlyStoneSet.has(key(x,y,initialState.size))));
  const friendlyEyeInvasionEvidence=positionEyeInvasionEvidence
    .filter(group=>group.targetColor===passer&&group.targetStones.some(([x,y])=>friendlyStoneSet.has(key(x,y,initialState.size))));
  const protectedLiberties=protectedLibertyGroups[0]?.protectedLiberties||[];
  let status='unresolved';
  if(search?.status==='captured') status='reply_forced_captured';
  else if(search?.status==='not_forced') status=protectedLibertyGroups.length
    ?'survives_with_two_protected_liberties':'survives';
  return {
    status,passer,responder,replyMove:{kind:'play',color:responder,x:firstMove.x,y:firstMove.y},
    targetStones:targetGroup.stones.map(index=>point(index,initialState.size)),
    searchStatus:search?.status||'unresolved',continuation:search?.principalVariation||[],
    finalTargetGroups:finalTargetGroups.map(group=>({stones:group.stones.map(index=>point(index,initialState.size)),liberties:group.liberties.map(index=>point(index,initialState.size))})),
    groupsWithTwoTrueEyesAfter:trueEyeGroups,
    groupsWithTwoSuicideProtectedLibertiesAfter:protectedGroups,
    groupsWithTwoProtectedLibertiesAfter:protectedLibertyGroups,
    eyeInvasionEvidenceAfter:eyeInvasionEvidence,
    positionEyeInvasionEvidenceAfter:positionEyeInvasionEvidence,
    positionGroupsWithTwoTrueEyesAfter:positionTrueEyeGroups,
    positionGroupsWithTwoSuicideProtectedLibertiesAfter:positionProtectedGroups,
    positionGroupsWithTwoProtectedLibertiesAfter:positionGroupsWithTwoProtectedLiberties,
    friendlyGroupsAdjacentToBlockedPointBefore:adjacentFriendlyGroups.map(group=>({stones:group.stones.map(index=>point(index,initialState.size)),liberties:group.liberties.map(index=>point(index,initialState.size))})),
    friendlyGroupsAfter:friendlyGroupsAfter.map(group=>({stones:group.stones.map(index=>point(index,initialState.size)),liberties:group.liberties.map(index=>point(index,initialState.size))})),
    friendlyGroupsWithTwoTrueEyesAfter:friendlyTrueEyeGroups,
    friendlyGroupsWithTwoSuicideProtectedLibertiesAfter:friendlyProtectedGroups,
    friendlyGroupsWithTwoProtectedLibertiesAfter:friendlyProtectedLibertyGroups,
    friendlyEyeInvasionEvidenceAfter:friendlyEyeInvasionEvidence,
    protectedLiberties,reason:search?.reason,
    nodes:search?.nodes||0,maxDepth:search?.maxDepth||14,
    defenderRepliesExamined:search?.defenderRepliesExamined||0,
    scope:search?.scope||'bounded-local-defender-replies-simple-ko-only',
  };
}

export function replayVariationFacts(problem, variation) {
  const variationId = variation.id || variation.variationId || null;
  let board = stateFromProblem(problem);
  const steps = [];
  const moves = Array.isArray(variation.moves) ? variation.moves : [];
  for (let moveIndex = 0; moveIndex < moves.length; moveIndex++) {
    const move = moves[moveIndex];
    try {
      if (move.color !== board.nextPlayer) {
        throw new Error('move turn order is invalid; expected ' + board.nextPlayer);
      }
      const analysis = analyzeMove(board, move);
      const next = analysis.outcome.state;
      steps.push({
        moveIndex,
        move: { kind: move.kind, color: move.color, ...(move.kind === 'play' ? { x: move.x, y: move.y } : {}) },
        capturedStones: analysis.outcome.captured.map(index => point(index, board.size)),
        capturedGroupsBefore: analysis.capturedBefore.map(group => describeGroup(group, board.size)),
        enemyGroupsPutInAtariAfter: analysis.enemyAtari.map(group => describeGroup(group, board.size)),
        friendlyGroupsJoinedBefore: analysis.friendlyBefore.map(group => describeGroup(group, board.size)),
        friendlyGroupsDiagonalContactsBefore: analysis.friendlyDiagonalBefore.map(group => describeGroup(group, board.size)),
        diagonalConnectionCandidate: analysis.friendlyDiagonalBefore.length >= 2,
        twoPointAtari: analysis.enemyAtari.length >= 2,
        netCaptureCandidates: move.kind === 'play'
          ? findEdgeNetCaptureCandidates(next, move.color)
          : [],
        opponentGroupsSharingMovePointBefore: analysis.opponentSharedBefore.map(group => describeGroup(group, board.size)),
        occupiesSharedOpponentLiberty: analysis.opponentSharedBefore.length >= 2,
        connectedFriendlyGroups: analysis.friendlyBefore.length >= 2,
        ownGroupAfter: move.kind === 'play'
          ? describeGroup({ ...analysis.ownGroup, color: move.color }, board.size)
          : null,
        eyeChanges: analysis.eyeChanges.map(change => ({
          color: change.color,
          point: point(change.index, board.size),
          before: change.before,
          after: change.after,
        })),
        koPointAfter: next.koPoint === null ? null : point(next.koPoint, next.size),
        groupsWithTwoTrueEyesAfter: groupsWithTwoTrueEyes(next),
        groupsWithTwoSuicideProtectedLibertiesAfter: groupsWithTwoSuicideProtectedLiberties(next),
        groupsWithTwoProtectedLibertiesAfter: groupsWithTwoProtectedLiberties(next),
        eyeInvasionEvidenceAfter: analyzeGroupEyeInvasions(next),
        throwInCaptureEvidenceAfter: move.kind === 'play' ? findThrowInCaptureEvidence(next, move) : null,
        throwInSnapbackCandidateAfter: move.kind === 'play' ? findThrowInSnapbackCandidate(next, move) : null,
      });
      board = next;
    } catch (error) {
      return {
        variationId, replayStatus: 'illegal', failedMoveIndex: moveIndex,
        error: error instanceof Error ? error.message : String(error), steps,
      };
    }
  }
  const initialState=stateFromProblem(problem);
  const attacker=initialState.nextPlayer;
  const atariChaseSequenceEvidence=findAtariChaseSequenceEvidence(problem,moves);
  const ladderCandidates=findLadderSequenceEvidence(problem,moves);
  const netCandidates=findNetSequenceCandidates(problem,moves);
  const chaseFacts=findLibertyChaseEvidence(initialState,board,moves,steps,attacker,atariChaseSequenceEvidence,ladderCandidates,netCandidates);
  return {
    variationId,replayStatus:'legal',steps,
    unreturnableConnections:findUnreturnableConnections(steps),
    snapbackSequences:findSnapbackSequences(steps),
    finalKoPoint:board.koPoint===null?null:point(board.koPoint,board.size),
    finalGroupsWithTwoTrueEyes:groupsWithTwoTrueEyes(board),
    finalGroupsWithTwoProtectedLiberties:groupsWithTwoProtectedLiberties(board),
    finalEyeInvasionEvidence:analyzeGroupEyeInvasions(board),
    netSequenceEvidence:chaseFacts.netSequenceEvidence,
    ladderSequenceEvidence:chaseFacts.ladderSequenceEvidence,
    atariChaseSequenceEvidence,
    libertyChaseEvidence:chaseFacts.libertyChaseEvidence,
    passReplyCounterfactualEvidence:analyzePassReplyCounterfactual(problem,moves[0]),
  };
}
function ruleSummary(state, move, analysis) {
  const groups = allGroups(state);
  const count = (color, test) => groups.filter(group => group.color === color && test(group.liberties.length)).length;
  const eyes = eyeMap(state);
  const eyeCount = (color, status) => [...eyes.values()].filter(eye => eye.color === color && eye.status === status).length;
  const opponent = move.color === 'black' ? 'white' : 'black';
  const damaged = analysis.eyeChanges.filter(change => change.color === opponent
    && change.before === 'true_eye' && ['false_eye', 'not_eye'].includes(change.after)).length;
  const ownedEyesBefore = ownedTrueEyeKeys(state);
  const ownedEyesAfter = ownedTrueEyeKeys(analysis.outcome.state);
  const created = [...ownedEyesAfter].filter(key => key.startsWith(move.color + ':')
    && !ownedEyesBefore.has(key)).length;
  const ownLiberties = analysis.ownGroup.liberties.length;
  return new Float32Array([
    state.size / BOARD_LIMIT,
    state.nextPlayer === 'black' ? 1 : 0,
    count('black', () => true),
    count('white', () => true),
    count('black', n => n === 1),
    count('white', n => n === 1),
    count('black', n => n === 2),
    count('white', n => n === 2),
    count('black', n => n >= 3),
    count('white', n => n >= 3),
    eyeCount('black', 'true_eye'),
    eyeCount('black', 'false_eye'),
    eyeCount('white', 'true_eye'),
    eyeCount('white', 'false_eye'),
    analysis.enemyAtari.length,
    analysis.capturedBefore.length,
    analysis.outcome.captured.length,
    analysis.friendlyBefore.length,
    analysis.friendlyDiagonalBefore.length,
    analysis.opponentSharedBefore.length,
    damaged,
    created,
    ownLiberties,
    analysis.ownGroup.stones.length,
    ownLiberties === 1 ? 1 : 0,
    move.color === 'black' ? 1 : 0,
    move.kind === 'pass' ? 1 : 0,
    0,
  ]);
}
function emptyRegions(state, groups) {
  const groupByStone = new Map();
  for (const group of groups) for (const stone of group.stones) groupByStone.set(stone, group);
  const seen = new Set(), regions = [];
  for (let start = 0; start < state.cells.length; start++) {
    if (state.cells[start] !== null || seen.has(start)) continue;
    const pending = [start], points = [], borderGroups = new Map(), borderColors = new Set(), edgeSides = new Set();
    while (pending.length) {
      const index = pending.shift();
      if (seen.has(index)) continue;
      seen.add(index); points.push(index);
      const [x, y] = point(index, state.size);
      if (x === 0) edgeSides.add('left');
      if (x === state.size - 1) edgeSides.add('right');
      if (y === 0) edgeSides.add('top');
      if (y === state.size - 1) edgeSides.add('bottom');
      for (const neighbor of neighbors(index, state.size)) {
        const color = state.cells[neighbor];
        if (color === null) {
          if (!seen.has(neighbor)) pending.push(neighbor);
        } else {
          borderColors.add(color);
          const group = groupByStone.get(neighbor);
          if (group) borderGroups.set(group.color + ':' + group.stones[0], group);
        }
      }
    }
    const colors = ['black', 'white'].filter(color => borderColors.has(color));
    const bordering = [...borderGroups.values()].sort((a, b) =>
      a.color.localeCompare(b.color) || a.stones[0] - b.stones[0]);
    const enclosingColor = colors.length === 1 && edgeSides.size < 4 ? colors[0] : null;
    regions.push({ points, borderingColors: colors, borderingGroups: bordering, edgeSides, enclosingColor });
  }
  return regions;
}
function sharedLiberties(groups) {
  const owners = new Map();
  for (const group of groups) for (const liberty of group.liberties) {
    if (!owners.has(liberty)) owners.set(liberty, []);
    owners.get(liberty).push(group);
  }
  return [...owners.entries()].filter(([, values]) => values.length > 1).map(([index, values]) => ({
    index, groups: values,
    blackGroupCount: values.filter(group => group.color === 'black').length,
    whiteGroupCount: values.filter(group => group.color === 'white').length,
  })).sort((a, b) => a.index - b.index);
}

function suicideProtectedLibertiesForGroup(state, group, cache = new Map()) {
  const opponent = group.color === 'black' ? 'white' : 'black';
  const probeState = { ...state, nextPlayer: opponent };
  const protectedPoints = [];
  for (const index of group.liberties) {
    const cacheKey = opponent + ':' + index;
    if (!cache.has(cacheKey)) {
      const [x, y] = point(index, state.size);
      try {
        applyMove(probeState, { kind: 'play', color: opponent, x, y });
        cache.set(cacheKey, false);
      } catch (error) {
        cache.set(cacheKey, String(error?.message || error).includes('suicide is forbidden'));
      }
    }
    if (cache.get(cacheKey)) protectedPoints.push(index);
  }
  return protectedPoints;
}
function groupsWithTwoSuicideProtectedLiberties(state) {
  const groups = allGroups(state), cache = new Map();
  return groups.flatMap(group => {
    const protectedLiberties = suicideProtectedLibertiesForGroup(state, group, cache);
    if (protectedLiberties.length < 2) return [];
    return [{
      color: group.color,
      stones: group.stones.map(index => point(index, state.size)),
      protectedLiberties: protectedLiberties.map(index => point(index, state.size)),
    }];
  });
}
function protectedLibertyEvidenceForGroup(state, group, cache = new Map()) {
  const opponent = group.color === 'black' ? 'white' : 'black';
  const probeState = { ...state, nextPlayer: opponent };
  const result = [];
  for (const index of group.liberties) {
    const cacheKey = group.color + ':' + group.stones.join(',') + ':' + index;
    if (!cache.has(cacheKey)) {
      const [x,y] = point(index,state.size);
      let evidence = null;
      try {
        const invasion = applyMove(probeState,{kind:'play',color:opponent,x,y});
        const invaded = groupAndLiberties(invasion.state,index);
        const invadedStones = new Set(invaded.stones);
        const captureReplies = [];
        // An immediately capturable invasion must be in atari; its only
        // capturing reply is to occupy its final liberty.
        if(invaded.liberties.length===1) {
          const [rx,ry] = point(invaded.liberties[0],state.size);
          const replyState = { ...invasion.state, nextPlayer: group.color };
          try {
            const reply = applyMove(replyState,{kind:'play',color:group.color,x:rx,y:ry});
            const captured = reply.captured.filter(stone=>invadedStones.has(stone));
            if(captured.length) captureReplies.push({
              move:{kind:'play',color:group.color,x:rx,y:ry},
              capturedStones:captured.map(stone=>point(stone,state.size)),
            });
          } catch {}
        }
        if(captureReplies.length) evidence={point:index,reason:'immediately_capturable',captureReplies};
      } catch(error) {
        if(String(error?.message||error).includes('suicide is forbidden')) {
          evidence={point:index,reason:'illegal_suicide',captureReplies:[]};
        }
      }
      cache.set(cacheKey,evidence);
    }
    const evidence=cache.get(cacheKey);
    if(evidence) result.push(evidence);
  }
  return result;
}
function groupsWithTwoProtectedLiberties(state) {
  const groups=allGroups(state),cache=new Map();
  return groups.flatMap(group=>{
    const evidence=protectedLibertyEvidenceForGroup(state,group,cache);
    if(evidence.length<2) return [];
    return [{
      color:group.color,
      stones:group.stones.map(index=>point(index,state.size)),
      protectedLiberties:evidence.map(item=>point(item.point,state.size)),
      protectionEvidence:evidence.map(item=>({
        point:point(item.point,state.size),
        reason:item.reason,
        captureReplies:item.captureReplies,
      })),
    }];
  });
}
function analyzeGroupEyeInvasions(state) {
  const groups=allGroups(state),groupByStone=new Map(),candidates=new Map();
  for(const group of groups) {
    for(const stone of group.stones) groupByStone.set(stone,group);
    candidates.set(groupIdentity(group),{group,points:new Set(),eyeStatusByPoint:new Map()});
  }
  for(const eye of eyeMap(state).values()) {
    const adjacent=new Map();
    for(const neighbor of neighbors(eye.index,state.size)) {
      if(state.cells[neighbor]!==eye.color) continue;
      const group=groupByStone.get(neighbor);
      if(group&&group.color===eye.color) adjacent.set(groupIdentity(group),group);
    }
    for(const group of adjacent.values()) {
      const entry=candidates.get(groupIdentity(group));
      entry.points.add(eye.index);
      entry.eyeStatusByPoint.set(eye.index,eye.status);
    }
  }
  for(const region of emptyRegions(state,groups)) {
    if(!region.enclosingColor) continue;
    for(const group of region.borderingGroups) {
      if(group.color!==region.enclosingColor) continue;
      const entry=candidates.get(groupIdentity(group));
      for(const index of region.points) entry.points.add(index);
    }
  }
  return groups.flatMap(group=>{
    const entry=candidates.get(groupIdentity(group));
    if(!entry.points.size) return [];
    const opponent=group.color==='black'?'white':'black';
    const probeState={...state,nextPlayer:opponent};
    const invasions=[];
    for(const index of [...entry.points].sort((a,b)=>a-b)) {
      const [x,y]=point(index,state.size);
      const move={kind:'play',color:opponent,x,y};
      try {
        const invasion=applyMove(probeState,move);
        const invaded=groupAndLiberties(invasion.state,index);
        const invadedStones=new Set(invaded.stones);
        const captureReplies=[];
        if(invaded.liberties.length===1) {
          const [rx,ry]=point(invaded.liberties[0],state.size);
          const replyState={...invasion.state,nextPlayer:group.color};
          try {
            const reply=applyMove(replyState,{kind:'play',color:group.color,x:rx,y:ry});
            const captured=reply.captured.filter(stone=>invadedStones.has(stone));
            if(captured.length) captureReplies.push({
              move:{kind:'play',color:group.color,x:rx,y:ry},
              capturedStones:captured.map(stone=>point(stone,state.size)),
            });
          } catch {}
        }
        const targetGroupsAfter=allGroups(invasion.state,group.color)
          .filter(item=>item.stones.some(stone=>group.stones.includes(stone)));
        invasions.push({
          point:point(index,state.size),
          eyeStatus:entry.eyeStatusByPoint.get(index)||null,
          legal:true,
          illegalityReason:null,
          invadedGroup:{color:opponent,stones:invaded.stones.map(stone=>point(stone,state.size)),liberties:invaded.liberties.map(liberty=>point(liberty,state.size))},
          targetGroupsAfter:targetGroupsAfter.map(item=>describeGroup(item,state.size)),
          immediateCaptureReplies:captureReplies,
        });
      } catch(error) {
        invasions.push({
          point:point(index,state.size),
          eyeStatus:entry.eyeStatusByPoint.get(index)||null,
          legal:false,
          illegalityReason:String(error?.message||error),
          invadedGroup:null,
          targetGroupsAfter:[],
          immediateCaptureReplies:[],
        });
      }
    }
    return [{
      targetColor:group.color,
      targetStones:group.stones.map(stone=>point(stone,state.size)),
      invasions,
    }];
  });
}
function positionFacts(state) {
  const groups = allGroups(state);
  const count = (color, predicate) => groups.filter(group => group.color === color && predicate(group)).length;
  const eyes = eyeMap(state);
  const eyeCount = (color, status) => [...eyes.values()].filter(eye => eye.color === color && eye.status === status).length;
  const shared = sharedLiberties(groups);
  const regions = emptyRegions(state, groups);
  const sharedByGroup = new Map(), contestedByGroup = new Map();
  for (const group of groups) {
    const id = group.color + ':' + group.stones.join(',');
    sharedByGroup.set(id, []);
    contestedByGroup.set(id, []);
  }
  for (const item of shared) for (const group of item.groups) {
    const id = group.color + ':' + group.stones.join(',');
    sharedByGroup.get(id).push(item.index);
    if (item.blackGroupCount > 0 && item.whiteGroupCount > 0) contestedByGroup.get(id).push(item.index);
  }
  const pressure = groups.map(group => {
    const id = group.color + ':' + group.stones.join(',');
    const sharedPoints = sharedByGroup.get(id) || [];
    return {
      group, sharedCount: sharedPoints.length,
      exclusiveCount: group.liberties.filter(liberty => !sharedPoints.includes(liberty)).length,
    };
  });
  const trueEyesByGroup = new Map(), enclosedRegionsByGroup = new Map();
  for (const group of groups) {
    const id = group.color + ':' + group.stones.join(',');
    trueEyesByGroup.set(id, []);
    enclosedRegionsByGroup.set(id, []);
  }
  for (const eye of eyes.values()) {
    const adjacent = new Map();
    for (const neighbor of neighbors(eye.index, state.size)) {
      if (state.cells[neighbor] !== eye.color) continue;
      const group = groups.find(item => item.color === eye.color && item.stones.includes(neighbor));
      if (group) adjacent.set(group.color + ':' + group.stones.join(','), group);
    }
    if (adjacent.size === 1) {
      const group = [...adjacent.values()][0];
      if (eye.status === 'true_eye') trueEyesByGroup.get(group.color + ':' + group.stones.join(',')).push(eye.index);
    }
  }
  for (const region of regions) {
    if (!region.enclosingColor || region.borderingGroups.length !== 1) continue;
    const group = region.borderingGroups[0];
    if (group.color === region.enclosingColor) {
      enclosedRegionsByGroup.get(group.color + ':' + group.stones.join(',')).push(region);
    }
  }
  const connections = [];
  for (let i = 0; i < groups.length; i++) {
    for (let j = i + 1; j < groups.length; j++) {
      const first = groups[i], second = groups[j];
      if (first.color !== second.color) continue;
      const secondLiberties = new Set(second.liberties);
      const points = first.liberties.filter(liberty => secondLiberties.has(liberty));
      if (points.length) connections.push({ color: first.color, points });
    }
  }
  return new Float32Array([
    count('black', () => true),
    count('black', group => group.liberties.length === 1),
    count('black', group => group.liberties.length === 2),
    count('black', group => group.liberties.length >= 3),
    groups.filter(group => group.color === 'black').reduce((sum, group) => sum + group.liberties.length, 0),
    count('white', () => true),
    count('white', group => group.liberties.length === 1),
    count('white', group => group.liberties.length === 2),
    count('white', group => group.liberties.length >= 3),
    groups.filter(group => group.color === 'white').reduce((sum, group) => sum + group.liberties.length, 0),
    eyeCount('black', 'true_eye'),
    eyeCount('white', 'true_eye'),
    eyeCount('black', 'false_eye'),
    eyeCount('white', 'false_eye'),
    shared.length,
    shared.filter(item => item.blackGroupCount > 0).length,
    shared.filter(item => item.whiteGroupCount > 0).length,
    shared.filter(item => item.blackGroupCount > 0 && item.whiteGroupCount > 0).length,
    regions.filter(region => region.enclosingColor === 'black').length,
    regions.filter(region => region.enclosingColor === 'black').reduce((sum, region) => sum + region.points.length, 0),
    regions.filter(region => region.enclosingColor === 'white').length,
    regions.filter(region => region.enclosingColor === 'white').reduce((sum, region) => sum + region.points.length, 0),
    pressure.filter(item => item.group.color === 'black' && item.group.liberties.length > 0 && item.exclusiveCount === 0 && item.sharedCount > 0).length,
    pressure.filter(item => item.group.color === 'white' && item.group.liberties.length > 0 && item.exclusiveCount === 0 && item.sharedCount > 0).length,
    pressure.filter(item => item.group.color === 'black').reduce((sum, item) => sum + item.exclusiveCount, 0),
    pressure.filter(item => item.group.color === 'white').reduce((sum, item) => sum + item.exclusiveCount, 0),
    pressure.filter(item => item.group.color === 'black').reduce((sum, item) => sum + item.sharedCount, 0),
    pressure.filter(item => item.group.color === 'white').reduce((sum, item) => sum + item.sharedCount, 0),
    groups.filter(group => group.color === 'black' && (trueEyesByGroup.get(group.color + ':' + group.stones.join(',')) || []).length >= 2).length,
    groups.filter(group => group.color === 'white' && (trueEyesByGroup.get(group.color + ':' + group.stones.join(',')) || []).length >= 2).length,
    groups.filter(group => group.color === 'black' && (enclosedRegionsByGroup.get(group.color + ':' + group.stones.join(',')) || []).length >= 2).length,
    groups.filter(group => group.color === 'white' && (enclosedRegionsByGroup.get(group.color + ':' + group.stones.join(',')) || []).length >= 2).length,
    connections.filter(item => item.color === 'black' && item.points.length === 1).length,
    connections.filter(item => item.color === 'white' && item.points.length === 1).length,
    connections.filter(item => item.color === 'black' && item.points.length > 1).length,
    connections.filter(item => item.color === 'white' && item.points.length > 1).length,
    state.nextPlayer === 'black' ? 1 : 0,
    state.koPoint === null ? 0 : 1,
    state.consecutivePasses,
  ]);
}

function positionFactsV4(state) {
  const base = positionFacts(state);
  const protectedGroups = groupsWithTwoSuicideProtectedLiberties(state);
  return Float32Array.from([
    ...base,
    protectedGroups.filter(group => group.color === 'black').length,
    protectedGroups.filter(group => group.color === 'white').length,
  ]);
}
function eyeOwnershipFacts(state) {
  const groups = allGroups(state);
  const eyes = eyeMap(state);
  const ownedByGroup = new Map();
  for (const group of groups) {
    ownedByGroup.set(group.color + ':' + group.stones.join(','), []);
  }
  const sharedByColor = { black: new Set(), white: new Set() };
  for (const eye of eyes.values()) {
    const adjacent = new Map();
    for (const neighbor of neighbors(eye.index, state.size)) {
      if (state.cells[neighbor] !== eye.color) continue;
      const group = groups.find(item => item.color === eye.color && item.stones.includes(neighbor));
      if (group) adjacent.set(group.color + ':' + group.stones.join(','), group);
    }
    if (adjacent.size > 1) {
      sharedByColor[eye.color].add(eye.index);
    } else if (adjacent.size === 1 && eye.status === 'true_eye') {
      const group = [...adjacent.values()][0];
      ownedByGroup.get(group.color + ':' + group.stones.join(',')).push(eye.index);
    }
  }
  return [
    groups.filter(group => group.color === 'black')
      .reduce((sum, group) => sum + ownedByGroup.get(group.color + ':' + group.stones.join(',')).length, 0),
    groups.filter(group => group.color === 'white')
      .reduce((sum, group) => sum + ownedByGroup.get(group.color + ':' + group.stones.join(',')).length, 0),
    sharedByColor.black.size,
    sharedByColor.white.size,
    groups.filter(group => group.color === 'black'
      && ownedByGroup.get(group.color + ':' + group.stones.join(',')).length === 1).length,
    groups.filter(group => group.color === 'white'
      && ownedByGroup.get(group.color + ':' + group.stones.join(',')).length === 1).length,
  ];
}
function positionFactsV5(state) {
  const base = positionFacts(state);
  const ownership = eyeOwnershipFacts(state);
  return Float32Array.from([...base.slice(0, 12), ...ownership, ...base.slice(12)]);
}
export function encodeMoveComparison(state, move) {
  if (move.color !== state.nextPlayer) throw new Error('Move color does not match next player');
  const played = analyzeMove(state, move);
  const passed = analyzeMove(state, { kind: 'pass', color: move.color });
  const playedAfter = positionFacts(played.outcome.state);
  const passedAfter = positionFacts(passed.outcome.state);
  const playedSummary = ruleSummary(state, move, played);
  const passedSummary = ruleSummary(state, { kind: 'pass', color: move.color }, passed);
  const result = new Float32Array(28 * 2 + 39 * 3);
  result.set(playedSummary, 0);
  result.set(passedSummary, 28);
  result.set(playedAfter, 56);
  result.set(passedAfter, 95);
  for (let i = 0; i < 39; i++) result[134 + i] = playedAfter[i] - passedAfter[i];
  return result;
}

export function encodeMoveComparisonV4(state, move) {
  if (move.color !== state.nextPlayer) throw new Error('Move color does not match next player');
  const played = analyzeMove(state, move);
  const passed = analyzeMove(state, { kind: 'pass', color: move.color });
  const playedAfter = positionFactsV4(played.outcome.state);
  const passedAfter = positionFactsV4(passed.outcome.state);
  const playedSummary = ruleSummary(state, move, played);
  const passedSummary = ruleSummary(state, { kind: 'pass', color: move.color }, passed);
  const result = new Float32Array(28 * 2 + 41 * 3);
  result.set(playedSummary, 0);
  result.set(passedSummary, 28);
  result.set(playedAfter, 56);
  result.set(passedAfter, 97);
  for (let i = 0; i < 41; i++) result[138 + i] = playedAfter[i] - passedAfter[i];
  return result;
}
export function encodeMoveComparisonV5(state, move) {
  if (move.color !== state.nextPlayer) throw new Error('Move color does not match next player');
  const played = analyzeMove(state, move);
  const passed = analyzeMove(state, { kind: 'pass', color: move.color });
  const playedAfter = positionFactsV5(played.outcome.state);
  const passedAfter = positionFactsV5(passed.outcome.state);
  const playedSummary = ruleSummary(state, move, played);
  const passedSummary = ruleSummary(state, { kind: 'pass', color: move.color }, passed);
  const result = new Float32Array(28 * 2 + 45 * 3);
  result.set(playedSummary, 0);
  result.set(passedSummary, 28);
  result.set(playedAfter, 56);
  result.set(passedAfter, 101);
  for (let i = 0; i < 45; i++) result[146 + i] = playedAfter[i] - passedAfter[i];
  return result;
}

/** Encode a teacher-evidenced prefix using the exact V4.5 rule-fact contract. */
export function encodeVariationSequenceV5(problem, variationId, lastMoveIndex) {
  const variation = problem.variations.find(item => item.id === variationId);
  if (!variation) throw new Error('V4 variation not found: ' + variationId);
  if (!Number.isInteger(lastMoveIndex) || lastMoveIndex < 0 || lastMoveIndex >= variation.moves.length) {
    throw new Error('V4 evidence move index is outside the variation');
  }
  let state = stateFromProblem(problem);
  const features = [];
  for (let index = 0; index <= lastMoveIndex; index++) {
    const move = variation.moves[index];
    if (!move) throw new Error('V4 variation move is missing at index ' + index);
    if (move.color !== state.nextPlayer) throw new Error('V4 variation turn order is invalid');
    features.push(Array.from(encodeMoveComparisonV5(state, move)));
    state = applyMove(state, move).state;
  }
  return features;
}
export function encodeMoveComparisonV2(state, move) {
  if (move.color !== state.nextPlayer) throw new Error('Move color does not match next player');
  const played = analyzeMove(state, move);
  const passed = analyzeMove(state, { kind: 'pass', color: move.color });
  const playedAfter = positionFacts(played.outcome.state).slice(0, 39);
  const passedAfter = positionFacts(passed.outcome.state).slice(0, 39);
  const legacySummary = summary => Float32Array.from([
    ...summary.slice(0, 18),
    ...summary.slice(19),
  ]);
  const playedSummary = legacySummary(ruleSummary(state, move, played));
  const passedSummary = legacySummary(ruleSummary(state, { kind: 'pass', color: move.color }, passed));
  const result = new Float32Array(27 * 2 + 39 * 3);
  result.set(playedSummary, 0);
  result.set(passedSummary, 27);
  result.set(playedAfter, 54);
  result.set(passedAfter, 93);
  for (let i = 0; i < 39; i++) result[132 + i] = playedAfter[i] - passedAfter[i];
  return result;
}
function softmax(values) {
  const maximum = Math.max(...values);
  const exps = values.map(value => Math.exp(value - maximum));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map(value => value / sum);
}
function sigmoid(value) { return 1 / (1 + Math.exp(-value)); }

export function createExplainerV4({ assetBaseUrl = '', maxTokens: _unused = 0 } = {}) {
  let loaded;
  async function initializeState() {
    if (loaded) return loaded;
    loaded = (async () => {
      const base = assetBaseUrl.endsWith('/') ? assetBaseUrl : assetBaseUrl + '/';
      const manifestBytes = await fetchBytes(base + 'manifest.json');
      const manifest = JSON.parse(new TextDecoder().decode(manifestBytes));
      const featureContractSupported = (
        manifest.preprocessingVersion === 'counterfactual-rule-features-v2'
        && manifest.inputFeatureCount === 171
        && manifest.inputFeatureNames?.length === 171
      ) || (
        manifest.preprocessingVersion === 'counterfactual-rule-features-v3'
        && manifest.inputFeatureCount === 173
        && manifest.inputFeatureNames?.length === 173
      ) || (
        manifest.preprocessingVersion === 'counterfactual-rule-features-v4'
        && manifest.inputFeatureCount === 179
        && manifest.inputFeatureNames?.length === 179
      ) || (
        manifest.preprocessingVersion === 'counterfactual-rule-features-v5'
        && manifest.inputFeatureCount === 191
      );
      if (manifest.schemaVersion !== '4.0.0'
        || !['weiqi-explainer-v4-purpose', 'weiqi-plm-v4-purpose'].includes(manifest.modelId)
        || !/^rule-conditioned-(?:(?:attention-|branch-consistent-|branch-outcome-)?sequence-purpose-classifier|bidirectional-gru-purpose-classifier)$/.test(manifest.modelType || '')
        || !featureContractSupported
        || manifest.runtime !== 'onnxruntime-web'
        || (manifest.inputFeatureNames !== undefined && (!Array.isArray(manifest.inputFeatureNames)
          || manifest.inputFeatureNames.length !== manifest.inputFeatureCount))
        || !Array.isArray(manifest.conceptNames) || !manifest.conceptNames.length
        || !Array.isArray(manifest.roleNames)
        || manifest.roleNames.join(',') !== ROLE_NAMES.join(',')
        || !/^[a-f0-9]{64}$/i.test(manifest.modelSha256 || '')) {
        throw new Error('Unsupported or incomplete V4 purpose manifest');
      }
      const modelBytes = await fetchBytes(base + manifest.modelFile);
      if (await sha256(modelBytes) !== manifest.modelSha256) throw new Error('V4 purpose model SHA-256 mismatch');
      const ort = await loadOrt();
      const session = await ort.InferenceSession.create(modelBytes, { executionProviders: ['wasm'] });
      return { ort, session, manifest, manifestSha256: await sha256(manifestBytes) };
    })();
    try { return await loaded; }
    catch (error) { loaded = undefined; throw error; }
  }
  return {
    async initialize() {
      const state = await initializeState();
      return { modelId: state.manifest.modelId, version: state.manifest.version };
    },
    async infer(problem) {
      if (!problem?.problemId) throw new Error('Puzzle problemId is required');
      if (!Array.isArray(problem.variations) || !problem.variations.length) {
        throw new Error('V4 purpose inference requires at least one answer variation');
      }
      const state = await initializeState();
      const initial = stateFromProblem(problem);
      const ordered = [...problem.variations].sort((a, b) => String(a.id).localeCompare(String(b.id)));
      const sequences = ordered;
      const variationOutputs = [];
      const ort = state.ort;
      for (const variation of sequences) {
        if (!variation.id || !Array.isArray(variation.moves) || !variation.moves.length) continue;
        let board = { ...initial, cells: initial.cells.slice() };
        let expected = problem.nextPlayer;
        const features = [];
        for (const move of variation.moves) {
          if (move.color !== expected) {
            throw new Error(variation.id + ': move turn order is invalid; expected ' + expected);
          }
          const encoded = state.manifest.inputFeatureCount === 171
            ? encodeMoveComparisonV2(board, move)
            : state.manifest.inputFeatureCount === 179
              ? encodeMoveComparisonV4(board, move)
              : state.manifest.inputFeatureCount === 191
                ? encodeMoveComparisonV5(board, move)
                : encodeMoveComparison(board, move);
          features.push(...encoded);
          board = applyMove(board, move).state;
          expected = expected === 'black' ? 'white' : 'black';
        }
        const input = Float32Array.from(features);
        const tensor = new ort.Tensor('float32', input, [1, variation.moves.length, state.manifest.inputFeatureCount]);
        const output = await state.session.run({ move_features: tensor });
        const roles = output.concept_roles?.data;
        const primary = output.primary_concept?.data;
        const outcome = output.variation_outcome?.data;
        if (!roles || !primary || roles.length !== state.manifest.conceptNames.length * 3
          || primary.length !== state.manifest.conceptNames.length) {
          throw new Error('V4 purpose model returned an unexpected output shape');
        }
        variationOutputs.push({
          variationId: variation.id,
          isCorrect: variation.role === 'correct',
          roleLogits: Array.from(roles),
          primaryLogits: Array.from(primary),
          outcomeLogits: outcome?.length === 2 ? Array.from(outcome) : null,
        });
      }
      if (!variationOutputs.length) throw new Error('No non-empty variation could be encoded for V4 inference');
      const average = rows => rows[0].map((_, index) =>
        rows.reduce((sum, row) => sum + row[index], 0) / rows.length);
      const decodePurpose = (roleLogits, primaryLogits) => {
        const primaryScores = softmax(primaryLogits);
        const concepts = state.manifest.conceptNames.map((concept, index) => {
          const roleScores = ROLE_NAMES.map((role, roleIndex) => ({
            role, score: sigmoid(roleLogits[index * 3 + roleIndex]),
          })).sort((a, b) => b.score - a.score);
          return {
            concept,
            role: roleScores[0].role,
            roleConfidence: Number(roleScores[0].score.toFixed(5)),
            primaryConfidence: Number(primaryScores[index].toFixed(5)),
          };
        }).sort((a, b) => b.primaryConfidence - a.primaryConfidence);
        const primaryConcept = concepts[0]?.concept || 'unknown';
        const confidence = primaryScores[0] || 0;
        const conceptRoles = concepts
          .filter(item => item.roleConfidence >= 0.35 || item.primaryConfidence >= 0.15)
          .slice(0, 10);
        return { primaryConcept, confidence, conceptRoles, concepts };
      };
      const correctOutputs = variationOutputs.filter(item => item.isCorrect);
      const aggregateOutputs = correctOutputs.length ? correctOutputs : variationOutputs;
      const decoded = decodePurpose(
        average(aggregateOutputs.map(item => item.roleLogits)),
        average(aggregateOutputs.map(item => item.primaryLogits)),
      );
      const { primaryConcept, confidence, conceptRoles, concepts } = decoded;
      const understanding = {
        schemaVersion: '4.0.0',
        recordType: 'understanding',
        problemId: problem.problemId,
        model: {
          modelId: state.manifest.modelId,
          version: state.manifest.version,
          artifactSha256: state.manifest.modelSha256,
        },
        primaryConcept,
        conceptRoles,
        purpose: {
          primaryConcept,
          confidence: Number(confidence.toFixed(5)),
          conceptRoles,
        },
        uncertainty: {
          level: confidence >= 0.75 ? 'medium' : 'high',
          reasons: ['purpose-prediction-is-a-model-hypothesis', 'concept-role-prediction-is-not-a-causal-proof'],
        },
        variationAnalyses: variationOutputs.map(item => {
          const hypothesis = decodePurpose(item.roleLogits, item.primaryLogits);
          const outcomeScores = item.outcomeLogits ? softmax(item.outcomeLogits) : null;
          const outcomeIndex = outcomeScores ? (outcomeScores[0] >= outcomeScores[1] ? 0 : 1) : -1;
          return {
            variationId: item.variationId,
            assessment: 'unresolved',
            reasoning: [],
            modelHypothesis: {
              primaryConcept: hypothesis.primaryConcept,
              confidence: Number(hypothesis.confidence.toFixed(5)),
              conceptRoles: hypothesis.conceptRoles,
              variationOutcome: outcomeIndex === 0 ? 'works' : outcomeIndex === 1 ? 'fails' : 'unresolved',
              variationOutcomeConfidence: outcomeScores ? Number(outcomeScores[outcomeIndex].toFixed(5)) : 0,
            },
            limitation: 'Model prediction only; no teacher-verified variation judgment is available for this branch.',
          };
        }),
        verifiedVariationFacts: ordered.map(variation => replayVariationFacts(problem, variation)),
        limitations: [
          'Deterministic replay facts report local captures, liberties, atari, group joins, eye changes, ko points, true-eye groups, suicide-protected liberties, and bounded one-liberty throw-in/snapback candidates under the configured simple-ko rules.',
          'Purpose predictions remain hypotheses; they do not prove strategic intent or unconditional life.',
          'The language layer must not contradict verifiedVariationFacts and must express uncertainty where replay or strategic evidence is incomplete.',
        ],
      };
      return {
        understanding,
        model: {
          modelId: state.manifest.modelId,
          version: state.manifest.version,
          artifactSha256: state.manifest.modelSha256,
          manifestSha256: state.manifestSha256,
        },
      };
    },
    async dispose() {
      if (!loaded) return;
      const state = await loaded;
      await state.session.release();
      loaded = undefined;
    },
  };
}
