import { test } from 'node:test'
import assert from 'node:assert/strict'
import { sharePct } from './share.js'

test('sharePct: 정수 %로 쓰고, 끝값은 1% 미만과 99% 초과로 둔다', () => {
  assert.equal(sharePct(null), '-')
  assert.equal(sharePct(0), '0%')
  assert.equal(sharePct(0.46), '46%')
  assert.equal(sharePct(0.51), '51%')
  assert.equal(sharePct(1), '100%')
  assert.equal(sharePct(0, 'below'), '1% 미만')
  assert.equal(sharePct(0.99, 'above'), '99% 초과')
  assert.equal(sharePct(0.99), '99%')
  // 화면에서 곱한 값(경로별 곱)은 bound 없이 값만으로 판단한다
  assert.equal(sharePct(0.004), '1% 미만')
  assert.equal(sharePct(0.9951), '99% 초과')
  assert.equal(sharePct(0.4625 * 0.1035), '5%')
})
